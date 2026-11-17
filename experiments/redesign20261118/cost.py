"""Normal-only, one-window latency with explicit stages and GPU co-tenancy.

Defaults are5 warmups and50 fixed validation windows. Raw input mode times
fit-scaler/view construction from authenticated, cached physical-unit rows;
CSV reading, timestamp joining, checkpoint loading and disk output are setup,
not part of one already-arrived report request. Prepared mode is a clearly
labeled smoke alternative and excludes scaler transformation.
"""
from __future__ import annotations
import argparse
import csv
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import numpy as np
import torch

try:
    from . import inference
    from .data import (COPY_INDICES, load_manifest, load_view, split_segments,
                       window_starts, pair_record, sha256)
    from .sampling_diagnostics import predict_with_diagnostics
except ImportError:
    import inference
    from data import (COPY_INDICES, load_manifest, load_view, split_segments,
                      window_starts, pair_record, sha256)
    from sampling_diagnostics import predict_with_diagnostics

HERE = Path(__file__).resolve().parent


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def command_rows(command, fields):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return [], str(error)
    if result.returncode:
        return [], result.stderr.strip() or f"exit{result.returncode}"
    rows = []
    for line in csv.reader(result.stdout.splitlines()):
        if len(line) == len(fields):
            rows.append(dict(zip(fields, (part.strip() for part in line))))
    return rows, None


def gpu_snapshot(device, physical_uuid=None):
    """Read compute PIDs without modifying or terminating any process."""
    if device.type != "cuda":
        return {"gpu": None, "compute_processes": [], "other_compute_processes": [],
                "physical_uuid": None, "resolution": "CPU run", "time_ns": time.time_ns()}
    gfields = ("index", "uuid", "pci.bus_id", "name", "memory.total", "driver_version")
    devices, device_error = command_rows(["nvidia-smi", "--query-gpu=" + ",".join(gfields),
                                          "--format=csv,noheader,nounits"], gfields)
    pfields = ("gpu_uuid", "pid", "process_name", "used_gpu_memory")
    processes, process_error = command_rows(["nvidia-smi", "--query-compute-apps=" + ",".join(pfields),
                                             "--format=csv,noheader,nounits"], pfields)
    props = torch.cuda.get_device_properties(device)
    property_uuid = str(getattr(props, "uuid", ""))
    own_pids = {str(os.getpid())}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NSpid:"):
                own_pids.update(line.split()[1:])
    except OSError:
        pass
    resolution = "previous snapshot" if physical_uuid else None
    if physical_uuid is None and property_uuid:
        matches = [row["uuid"] for row in devices
                   if row["uuid"] == property_uuid or row["uuid"].removeprefix("GPU-") == property_uuid.removeprefix("GPU-")]
        if len(matches) == 1:
            physical_uuid, resolution = matches[0], "torch device UUID"
    if physical_uuid is None:
        matches = {row["gpu_uuid"] for row in processes if row["pid"] in own_pids}
        if len(matches) == 1:
            physical_uuid, resolution = matches.pop(), "current process on physical GPU"
    if physical_uuid is None:
        logical = device.index if device.index is not None else torch.cuda.current_device()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        selected = visible[logical].strip() if len(visible) > logical and visible[logical].strip() else str(logical)
        matches = [row["uuid"] for row in devices if row["index"] == selected or row["uuid"].startswith(selected)]
        if len(matches) == 1:
            physical_uuid, resolution = matches[0], "CUDA_VISIBLE_DEVICES/logical-index fallback"
    active = [row for row in processes if row["gpu_uuid"] == physical_uuid] if physical_uuid else processes
    others = [row for row in active if row["pid"] not in own_pids]
    return {"time_ns": time.time_ns(), "physical_uuid": physical_uuid,
            "resolution": resolution or "unresolved; all GPUs listed conservatively",
            "gpu": next((row for row in devices if row["uuid"] == physical_uuid), None),
            "torch_device_name": props.name, "torch_device_uuid": property_uuid or None,
            "compute_processes": active, "other_compute_processes": others,
            "own_pid_candidates": sorted(own_pids),
            "query_errors": {"devices": device_error, "processes": process_error}}


@contextmanager
def instrument(model):
    """Observe frozen inference with disjoint synchronous stage measurements.

    Hooks and Tensor method wrappers are local to this single-threaded profiling
    process and restored even on failure. Kernel barriers make stages additive;
    the uninstrumented wall measurement below reports their timing overhead.
    """
    device = next(model.parameters()).device
    stages = {"model_forward_ms": 0.0, "sampler_and_mask_transfer_ms": 0.0,
              "input_tensor_transfer_ms": 0.0, "return_to_host_ms": 0.0}
    state = {"in_forward": False, "in_sampler": False, "forward_start": 0.0}
    original_sampler = inference.paired_gumbels
    original_cpu, original_to = torch.Tensor.cpu, torch.Tensor.to

    def before(module, args, kwargs):
        synchronize(device)
        state["in_forward"] = True
        state["forward_start"] = time.perf_counter()

    def after(module, args, kwargs, output):
        synchronize(device)
        stages["model_forward_ms"] += (time.perf_counter() - state["forward_start"]) * 1000
        state["in_forward"] = False

    def sampler(*args, **kwargs):
        synchronize(device)
        begin = time.perf_counter()
        state["in_sampler"] = True
        try:
            value = original_sampler(*args, **kwargs)
            synchronize(device)
            stages["sampler_and_mask_transfer_ms"] += (time.perf_counter() - begin) * 1000
            return value
        finally:
            state["in_sampler"] = False

    def cpu(tensor, *args, **kwargs):
        if state["in_forward"] or state["in_sampler"]:
            return original_cpu(tensor, *args, **kwargs)
        synchronize(device)
        begin = time.perf_counter()
        value = original_cpu(tensor, *args, **kwargs)
        stages["return_to_host_ms"] += (time.perf_counter() - begin) * 1000
        return value

    def transfer(tensor, *args, **kwargs):
        if state["in_forward"] or state["in_sampler"] or tensor.device.type != "cpu":
            return original_to(tensor, *args, **kwargs)
        begin = time.perf_counter()
        value = original_to(tensor, *args, **kwargs)
        if value.device.type == "cuda":
            synchronize(value.device)
            stages["input_tensor_transfer_ms"] += (time.perf_counter() - begin) * 1000
        return value

    hooks = [model.register_forward_pre_hook(before, with_kwargs=True),
             model.register_forward_hook(after, with_kwargs=True)]
    inference.paired_gumbels = sampler
    torch.Tensor.cpu, torch.Tensor.to = cpu, transfer
    try:
        yield stages
    finally:
        inference.paired_gumbels = original_sampler
        torch.Tensor.cpu, torch.Tensor.to = original_cpu, original_to
        for hook in hooks:
            hook.remove()


def load_inputs(root, manifest, view, input_stage, raw_root=None):
    arrays = {record: load_view(root, record, view) for record in ("train1", "train2")}
    timestamps = {record: np.load(root / record / "timestamps.npy", mmap_mode="r", allow_pickle=False)
                  for record in arrays}
    identities = {f"{r}/{name}": sha256(root / r / name) for r in arrays
                  for name in (f"{view}.npy", "timestamps.npy")}
    if input_stage == "prepared":
        return arrays, timestamps, None, identities
    physical, raw_root = {}, Path(raw_root or manifest["raw_root"])
    for record in arrays:
        for folder, prefix in (("hai-23.05", "hai"), ("haiend-23.05", "end")):
            name = f"{folder}/{prefix}-{record}.csv"
            actual = sha256(raw_root / name)
            if actual != manifest["raw_sha256"][name]:
                raise ValueError(f"raw source differs: {name}")
            identities[name] = actual
        values, stamps, *_ = pair_record(raw_root, record)
        if not np.array_equal(stamps.to_numpy(dtype="datetime64[ns]"), timestamps[record]):
            raise ValueError("raw and prepared timestamp support differs")
        physical[record] = values
    scaler_path = root / "scaler_state.npz"
    identities["scaler_state.npz"] = sha256(scaler_path)
    if identities["scaler_state.npz"] != manifest["array_sha256"]["scaler_state.npz"]:
        raise ValueError("scaler state differs from preparation manifest")
    with np.load(scaler_path, allow_pickle=False) as state:
        scaler = {key: state[key].copy() for key in ("mean", "scale")}
    return physical, timestamps, scaler, identities


def preprocess(values, start, length, view, scaler):
    window = np.array(values[start:start + length], copy=True, order="C")
    if scaler is not None:
        window = ((window - scaler["mean"]) / scaler["scale"]).astype(np.float32)
        if view == "B":
            window = np.ascontiguousarray(window[:, :29])
        elif view == "copy":
            base = window[:, :29]
            window = np.column_stack((base, base[:, COPY_INDICES]))
    return np.ascontiguousarray(window[None], dtype=np.float32)


def measured_request(model, raw, start, identity, seed, view, scaler, draws,
                     model_batch_size, cadence, components, stages_enabled):
    device = next(model.parameters()).device
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    windows = preprocess(raw, start, model.config.seq_len, view, scaler)
    after_preprocessing = time.perf_counter()

    def invoke():
        if components == "all":
            return predict_with_diagnostics(model, windows, [identity], seed,
                draws=draws, batch_size=model_batch_size, include_frequency=True)
        return inference.predict_windows(model, windows, [identity], seed,
                                          draws=draws, batch_size=model_batch_size)

    if stages_enabled:
        with instrument(model) as stages:
            result = invoke()
    else:
        stages = {}
        result = invoke()
    synchronize(device)
    after_inference = time.perf_counter()
    energy = result["energy"][0]
    report_score = float(energy[-cadence:].mean(axis=1, dtype=np.float64).max())
    rank_energy = energy[-min(64, model.config.seq_len):].mean(axis=0, dtype=np.float64)
    rank_order = np.argsort(-rank_energy, kind="stable")
    if not np.isfinite(report_score) or not np.isfinite(rank_energy).all():
        raise FloatingPointError("nonfinite latency readout")
    finish = time.perf_counter()
    inference_ms = (after_inference - after_preprocessing) * 1000
    if stages_enabled:
        other = inference_ms - sum(stages.values())
        if other < -1e-6:
            raise AssertionError("overlapping profiling stages")
        stages["host_assembly_checks_and_score_aggregation_ms"] = max(other, 0.0)
    row = {"preprocessing_ms": (after_preprocessing - begin) * 1000,
           "inference_including_transfer_and_scoring_ms": inference_ms,
           "report_readout_ms": (finish - after_inference) * 1000,
           "total_ms": (finish - begin) * 1000, **stages,
           "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
           "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
           "report_score": report_score,
           "rank_order": ";".join(map(str, rank_order)),
           "score_sha256": hashlib.sha256(result["energy"].tobytes()).hexdigest()}
    return row


def summarize(rows):
    metrics = {}
    for key in rows[0]:
        if key.endswith("_ms") or key.startswith("peak_gpu_"):
            values = [row[key] for row in rows if row[key] is not None]
            if values:
                metrics[key] = {"median": float(np.median(values)),
                                "p95": float(np.quantile(values, .95, method="linear")),
                                "maximum": float(np.max(values))}
    return metrics


def run(args):
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    model, checkpoint = inference.load_model(args.checkpoint, args.device)
    device = next(model.parameters()).device
    manifest = load_manifest(root)
    if sha256(root / "manifest.json") != checkpoint["contract"]["data_manifest_sha256"]:
        raise ValueError("prepared data differs from fit")
    for name in ("model.py", "inference.py"):
        if sha256(HERE / name) != checkpoint["contract"]["source_sha256"][name]:
            raise ValueError(f"frozen model dependency differs: {name}")
    length = model.config.seq_len
    cadence = length if args.cadence is None else args.cadence
    if not 1 <= cadence <= length:
        raise ValueError("cadence must be within one window")
    windows = [(r, int(s)) for r in ("train1", "train2")
               for s in window_starts(split_segments(manifest, r, "validation"), length)]
    if len(windows) < args.measurements:
        raise ValueError("fewer validation windows than requested measurements")
    chosen = np.linspace(0, len(windows) - 1, args.measurements, dtype=int)
    selected = [windows[i] for i in chosen]
    arrays, timestamps, scaler, input_hashes = load_inputs(root, manifest, checkpoint["input"],
                                                         args.input_stage, args.raw_root)
    for name, expected in checkpoint["contract"]["normal_input_sha256"].items():
        if input_hashes.get(name) != expected:
            raise ValueError(f"normal input differs from fit: {name}")
    snapshots = [gpu_snapshot(device)]
    common = dict(model=model, seed=checkpoint["seed"], view=checkpoint["input"], scaler=scaler,
                  draws=args.draws, model_batch_size=args.model_batch_size, cadence=cadence,
                  components=args.components)
    def request(item, timed):
        record, start = item
        identity = (record, int(np.asarray(timestamps[record][start], dtype="datetime64[ns]").astype(np.int64)))
        return measured_request(raw=arrays[record], start=start, identity=identity,
                                stages_enabled=timed, **common)
    for i in range(args.warmups):
        request(selected[i % len(selected)], False)
    snapshots.append(gpu_snapshot(device, snapshots[0]["physical_uuid"]))
    plain, detailed = [], []
    for i, item in enumerate(selected):
        # Main end-to-end number is uninstrumented. A paired second request
        # estimates stages separately and exposes synchronization/hook overhead.
        a, b = request(item, False), request(item, True)
        if a["score_sha256"] != b["score_sha256"]:
            raise AssertionError("profiling changed fixed-window predictions")
        record, start = item
        plain.append({"measurement": i, "record": record, "start": start, **a})
        detailed.append({"measurement": i, "record": record, "start": start, **b})
        if (i + 1) % 10 == 0 or i + 1 == len(selected):
            snapshots.append(gpu_snapshot(device, snapshots[0]["physical_uuid"]))
            print(json.dumps({"measured_windows": i + 1, "total_windows": len(selected),
                              "last_total_ms": a["total_ms"]}), flush=True)
    for name, rows in (("measurements.csv", plain), ("stage_measurements.csv", detailed)):
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    others = {(row["gpu_uuid"], row["pid"], row["process_name"])
              for snapshot in snapshots for row in snapshot["other_compute_processes"]}
    result = {"normal_only": True, "split": "validation", "records": ["train1", "train2"],
              "cpu_threads": args.threads, "torch_cpu_threads": torch.get_num_threads(),
              "output_sha256": {name: sha256(out / name) for name in
                                ("measurements.csv", "stage_measurements.csv")},
              "window_selection": f"{args.measurements} equally spaced indices of frozen full validation list",
              "full_validation_window_count": len(windows), "measured_windows": len(selected),
              "warmups": args.warmups, "physical_window_batch_size": 1,
              "model_example_batch_size": args.model_batch_size, "draws": args.draws,
              "access_views_per_window": 1 if model.config.access == "ordinary" else model.config.target_count,
              "forward_examples_per_request": args.draws * (1 if model.config.access == "ordinary" else model.config.target_count),
              "cadence": cadence, "score_components": args.components, "input_stage": args.input_stage,
              "scope": ("cached physical-unit window -> fitted scaling/view -> sampled inference -> host scores -> report/rank"
                        if scaler is not None else "cached prepared window -> sampled inference -> host scores -> report/rank; scaler excluded"),
              "excluded_setup": ["CSV disk read", "timestamp join", "checkpoint loading", "artifact writes", "network/operator delay"],
              "main_uninstrumented": summarize(plain), "separate_stage_profile": summarize(detailed),
              "stage_instrumentation_median_overhead_ms": float(np.median(
                  [b["total_ms"] - a["total_ms"] for a, b in zip(plain, detailed)])),
              "checkpoint_sha256": sha256(args.checkpoint), "model_config": checkpoint["model_config"],
              "parameters": sum(p.numel() for p in model.parameters()), "seed": checkpoint["seed"],
              "input": checkpoint["input"], "data_manifest_sha256": sha256(root / "manifest.json"),
              "input_sha256": input_hashes,
              "source_sha256": {name: sha256(HERE / name) for name in
                                ("cost.py", "model.py", "inference.py", "sampling_diagnostics.py", "data.py")},
              "selected_windows": [{"record": r, "start": s} for r, s in selected],
              "gpu_snapshots": snapshots, "other_compute_processes_observed":
              [{"gpu_uuid": gpu, "pid": pid, "process_name": name} for gpu, pid, name in sorted(others)],
              "gpu_exclusivity_established": device.type == "cuda" and not others and
                  all(s["physical_uuid"] and not any(s.get("query_errors", {}).values()) and
                      any(row["pid"] in s["own_pid_candidates"] for row in s["compute_processes"])
                      for s in snapshots),
              "hardware": {"hostname": socket.gethostname(), "cpu": platform.processor(),
                           "device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
              "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
                           "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None},
              "wall_clock_end_ns": time.time_ns()}
    (out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "COMPLETED", "receipt": str(out / "receipt.json"),
                      "latency_ms": result["main_uninstrumented"]["total_ms"],
                      "other_compute_processes": len(others)}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model-batch-size", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--measurements", type=int, default=50)
    parser.add_argument("--cadence", type=int)
    parser.add_argument("--components", choices=("time", "all"), default="time")
    parser.add_argument("--input-stage", choices=("raw", "prepared"), default="raw")
    parser.add_argument("--raw-root")
    args = parser.parse_args()
    if min(args.draws, args.model_batch_size, args.warmups, args.measurements) < 1:
        raise ValueError("positive counts required")
    run(args)
