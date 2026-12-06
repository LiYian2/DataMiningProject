"""Full-support offline and report prediction, sharing each unique window draw.

Example:
  python predict.py --data-dir PREPARED --checkpoint FIT/checkpoint_002000.pt \
    --record train1 --split calibration --out PREDICTIONS --device cuda

Training imports the frozen inference.py core, not this record-output CLI.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

try:
    from .data import COLUMNS_BY_VIEW, load_manifest, load_view, split_segments, sha256
    from .evaluate import offline_schedule, report_schedule
    from .inference import load_model, predict_windows
    from .sampling_diagnostics import predict_with_diagnostics
except ImportError:
    from data import COLUMNS_BY_VIEW, load_manifest, load_view, split_segments, sha256
    from evaluate import offline_schedule, report_schedule
    from inference import load_model, predict_windows
    from sampling_diagnostics import predict_with_diagnostics

HERE = Path(__file__).resolve().parent
COMPONENTS = ("energy", "mean_prediction", "mean_error_energy", "prediction_variance",
              "frequency_energy", "joint_energy")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checkpoint_hashes(freeze):
    """Accept explicit checkpoint SHA lists or nested candidate checkpoint keys."""
    found = set()
    if isinstance(freeze, dict):
        for key, value in freeze.items():
            if key in ("eligible_checkpoint_sha256", "checkpoint_sha256") and isinstance(value, list):
                found.update(x for x in value if isinstance(x, str))
            elif key.endswith("checkpoint_sha256") and isinstance(value, str):
                found.add(value)
            elif isinstance(value, (dict, list)):
                found.update(checkpoint_hashes(value))
    elif isinstance(freeze, list):
        for value in freeze:
            found.update(checkpoint_hashes(value))
    return found


def allocate_schedule(schedule, timestamps, targets):
    if not schedule:
        raise ValueError("requested split has no legal full history window")
    counts = [row["n_emitted"] for row in schedule]
    offsets = np.r_[0, np.cumsum(counts)]
    point_count = int(offsets[-1])
    result = {name: np.empty((point_count, targets), dtype=np.float32) for name in COMPONENTS}
    result.update(row_index=np.empty(point_count, dtype=np.int64),
                  time_ns=np.empty(point_count, dtype=np.int64),
                  available_at=np.empty(point_count, dtype=np.int64),
                  # Aggregate the saved float32 point energies in float64 and
                  # retain that precision through strict thresholds and ranks.
                  score=np.empty(len(schedule), dtype=np.float64),
                  rank_energy=np.empty((len(schedule), targets), dtype=np.float64),
                  frequency_score=np.empty(len(schedule), dtype=np.float64),
                  joint_score=np.empty(len(schedule), dtype=np.float64),
                  rank_frequency_energy=np.empty((len(schedule), targets), dtype=np.float64),
                  rank_joint_energy=np.empty((len(schedule), targets), dtype=np.float64))
    for key in ("segment_id", "window_start", "window_end_exclusive", "emit_start", "emit_end_exclusive"):
        result[key] = np.array([row[key] for row in schedule], dtype=np.int64)
    result["q"] = np.array([row["available_at"] for row in schedule], dtype=np.int64)
    result["report_time_ns"] = np.asarray(timestamps[result["q"]], dtype="datetime64[ns]").astype(np.int64)
    result["complete_report"] = np.array([row["complete_report"] for row in schedule], dtype=bool)
    result["partial_kind"] = np.array([row["partial_kind"] for row in schedule], dtype="U8")
    for i, row in enumerate(schedule):
        where = slice(offsets[i], offsets[i + 1])
        rows = np.arange(row["emit_start"], row["emit_end_exclusive"])
        result["row_index"][where] = rows
        result["time_ns"][where] = np.asarray(timestamps[rows], dtype="datetime64[ns]").astype(np.int64)
        result["available_at"][where] = row["available_at"]
    return result, offsets


def predict_schedules(model, array, timestamps, record, schedules, training_seed, *, draws=8,
                      batch_size=32, window_batch_size=None, progress=None):
    """Infer the union once; the same raw energies feed all report cadences.

    This guarantees exact R=L/offline equality on their common point support,
    even if backend matrix multiplication has tiny batch-dependent roundoff.
    """
    cfg = model.config
    window_batch_size = batch_size if window_batch_size is None else window_batch_size
    if window_batch_size < 1:
        raise ValueError("window_batch_size must be positive")
    outputs, offsets, destinations = {}, {}, {}
    for mode, schedule in schedules.items():
        outputs[mode], offsets[mode] = allocate_schedule(schedule, timestamps, cfg.target_count)
        for i, row in enumerate(schedule):
            destinations.setdefault(row["window_start"], []).append((mode, i, row))
    starts = sorted(destinations)
    start_time = time.perf_counter()
    for first in range(0, len(starts), window_batch_size):
        selected = starts[first:first + window_batch_size]
        windows = np.stack([array[start:start + cfg.seq_len] for start in selected])
        identities = [(record, int(np.asarray(timestamps[start], dtype="datetime64[ns]").astype(np.int64)))
                      for start in selected]
        predicted = predict_with_diagnostics(model, windows, identities, training_seed,
                                    draws=draws, batch_size=batch_size)
        for j, start in enumerate(selected):
            for mode, i, row in destinations[start]:
                output = outputs[mode]
                destination = slice(offsets[mode][i], offsets[mode][i + 1])
                emitted = slice(row["emit_start"] - start, row["emit_end_exclusive"] - start)
                for component in COMPONENTS:
                    output[component][destination] = predicted[component][j, emitted]
                energy = predicted["energy"][j]
                output["score"][i] = energy[emitted].mean(axis=1, dtype=np.float64).max()
                output["rank_energy"][i] = energy[-min(64, cfg.seq_len):].mean(axis=0, dtype=np.float64)
                for component, prefix in (("frequency_energy", "frequency"), ("joint_energy", "joint")):
                    full = predicted[component][j]
                    output[f"{prefix}_score"][i] = full[emitted].mean(axis=1, dtype=np.float64).max()
                    output[f"rank_{prefix}_energy"][i] = full[-min(64, cfg.seq_len):].mean(axis=0, dtype=np.float64)
        if progress is not None:
            progress(min(first + len(selected), len(starts)), len(starts), time.perf_counter() - start_time)
    replay = None
    key = f"R{cfg.seq_len}"
    if "offline" in outputs and key in outputs:
        offline, report = outputs["offline"], outputs[key]
        index = np.searchsorted(offline["row_index"], report["row_index"])
        if not np.array_equal(offline["row_index"][index], report["row_index"]):
            raise AssertionError("R=L point support is not a subset of offline support")
        for component in (*COMPONENTS, "available_at"):
            if not np.array_equal(offline[component][index], report[component]):
                raise AssertionError(f"R=L replay differs from offline: {component}")
        replay = {"exact_on_common_support": True, "common_points": len(index)}
    diagnostics = {"unique_windows": len(starts), "schedule_windows": {k: len(v) for k, v in schedules.items()},
                   "window_draw_forwards": len(starts) * draws * (1 if cfg.access == "ordinary" else cfg.target_count),
                   "R_equals_L_replay": replay, "inference_seconds": time.perf_counter() - start_time}
    return outputs, diagnostics


def run(args):
    root, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checkpoint = Path(args.checkpoint)
    checkpoint_sha = sha256(checkpoint)
    if args.record.startswith("test"):
        if args.freeze is None:
            raise ValueError("attack inference requires --freeze with an eligible checkpoint SHA")
        freeze = json.loads(Path(args.freeze).read_text())
        if checkpoint_sha not in checkpoint_hashes(freeze):
            raise ValueError("checkpoint is absent from the candidate freeze")
    model, payload = load_model(checkpoint, args.device)
    for name in ("model.py", "inference.py"):
        expected = payload["contract"]["source_sha256"][name]
        if sha256(HERE / name) != expected:
            raise ValueError(f"prediction dependency differs from fit: {name}")
    manifest = load_manifest(root)
    if sha256(root / "manifest.json") != payload["contract"]["data_manifest_sha256"]:
        raise ValueError("prepared-data manifest differs from fitted model")
    view = payload["input"]
    array = load_view(root, args.record, view)
    timestamps = np.load(root / args.record / "timestamps.npy", mmap_mode="r", allow_pickle=False)
    if array.shape != (len(timestamps), len(COLUMNS_BY_VIEW[view])):
        raise ValueError("prepared input shape mismatch")
    segments = split_segments(manifest, args.record, args.split)
    length = model.config.seq_len
    # Cadences are fixed externally; no attack values select a period.
    periods = sorted(set(args.periods if args.periods is not None else (128, length)))
    schedules = {}
    if args.mode in ("offline", "both"):
        schedules["offline"] = offline_schedule(segments, length)
    if args.mode in ("report", "both"):
        for period in periods:
            schedules[f"R{period}"] = report_schedule(segments, length, period)
    input_hashes = {f"{args.record}/{name}": sha256(root / args.record / name)
                    for name in (f"{view}.npy", "timestamps.npy")}
    contract = {"record": args.record, "split": args.split, "checkpoint_sha256": checkpoint_sha,
                "seed": payload["seed"], "input": view, "mask": model.config.mask_mode,
                "access": model.config.access, "length": length, "draws": args.draws,
                "modes": list(schedules), "input_sha256": input_hashes,
                "data_manifest_sha256": sha256(root / "manifest.json"),
                "source_sha256": {name: sha256(HERE / name) for name in
                                  ("model.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py")},
                "freeze_sha256": sha256(args.freeze) if args.freeze else None,
                "frequency_score_definition": "mean per-draw complex-modulus local FFT error; patch32/stride1; geometric coverage",
                "joint_score_definition": "TIME + 0.05*FREQ"}
    manifest_path = out / f"{args.record}_{args.split}_prediction_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("status") == "COMPLETED" and previous.get("contract") == contract:
            if all((out / row["path"]).is_file() and sha256(out / row["path"]) == row["sha256"]
                   for row in previous["artifacts"]):
                print(json.dumps({"status": "ALREADY_COMPLETED", "manifest": str(manifest_path)}))
                return previous
        if not args.resume:
            raise FileExistsError("existing prediction differs or is incomplete; use --resume to recompute")
    write_json(manifest_path, {"status": "RUNNING", "contract": contract})
    last_log = [0.0]
    def progress(done, total, elapsed):
        if done == total or elapsed - last_log[0] >= 30:
            print(json.dumps({"record": args.record, "split": args.split,
                              "completed_windows": done, "total_windows": total,
                              "elapsed_seconds": elapsed}), flush=True)
            last_log[0] = elapsed
    try:
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        arrays, diagnostics = predict_schedules(model, array, timestamps, args.record, schedules,
            payload["seed"], draws=args.draws, batch_size=args.batch_size,
            window_batch_size=args.window_batch_size, progress=progress)
        artifacts = []
        for mode, values in arrays.items():
            name = f"{args.record}_{args.split}_{mode}.npz"
            path = out / name
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, **values)
            temporary.replace(path)
            artifacts.append({"record": args.record, "split": args.split, "mode": mode,
                              "path": name, "sha256": sha256(path),
                              "points": len(values["row_index"]), "reports": len(values["q"]),
                              "complete_reports": int(values["complete_report"].sum())})
        result = {"status": "COMPLETED", "contract": contract, "artifacts": artifacts,
                  "diagnostics": diagnostics, "label_arrays_read": False,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None}
        write_json(manifest_path, result)
        print(json.dumps({"status": "COMPLETED", "manifest": str(manifest_path), **diagnostics}), flush=True)
        return result
    except Exception:
        write_json(manifest_path, {"status": "FAILED", "contract": contract,
                                   "traceback": traceback.format_exc()})
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--record", choices=("train1", "train2", "train3", "train4", "test1", "test2"), required=True)
    p.add_argument("--split", choices=("fit", "validation", "calibration", "evaluation", "all"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("offline", "report", "both"), default="both")
    p.add_argument("--periods", type=int, nargs="+")
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--window-batch-size", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--freeze", help="required for tests; JSON containing eligible checkpoint SHA values")
    p.add_argument("--resume", action="store_true", help="recompute an incomplete prediction artifact")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.batch_size < 1 or args.draws < 1:
        raise ValueError("batch and draw counts must be positive")
    run(args)
