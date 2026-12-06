"""One-pilot normal validation acceptance; never calibrate or inspect attacks.

Uses only train1/train2 validation of the existing L256 B/frequency seed9001
pilot best checkpoint. Predictions are written by the unchanged predict CLI.
A read-only observer checks each sampled window and records independent report
reductions; no additional GPU forwards are used. Evaluator arithmetic is checked
with an explicitly fixed +infinity sentinel, synthetic all-normal labels, and
zero events. No empirical quantile, operating point, or threshold is selected.

python -m experiments.redesign20261118.normal_acceptance --data-dir PREPARED \
  --checkpoint PILOT/BEST.pt --out FRESH --draws 8 --threads 4
python -B experiments/redesign20261118/normal_acceptance.py --self-test
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import socket
import subprocess
import time
import traceback
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDS = ("train1", "train2")
LENGTH = 256
TARGETS = 15
POINT_COMPONENTS = ("energy", "mean_prediction", "mean_error_energy", "prediction_variance", "frequency_energy", "joint_energy")
SCORES = (("energy", "score", "rank_energy"), ("frequency_energy", "frequency_score", "rank_frequency_energy"),
          ("joint_energy", "joint_score", "rank_joint_energy"))
SOURCES = ("normal_acceptance.py", "predict.py", "inference.py", "sampling_diagnostics.py", "evaluate.py", "model.py", "data.py")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def independent_schedule(segments, mode, length=LENGTH):
    """Direct policy reconstruction, independent of evaluate's schedule helpers."""
    rows = []
    for sid, (a, b) in enumerate(segments):
        if b - a < length:
            continue
        if mode == "offline":
            full = (b-a)//length
            entries = [(a+i*length, a+(i+1)*length-1, a+i*length, True, "none") for i in range(full)]
            if full*length != b-a:
                entries.append((b-length, b-1, a+full*length, False, "tail"))
        else:
            period = int(mode[1:]); first = a+length-1
            ends = [first+i*period for i in range((b-1-first)//period+1)]
            if ends[-1] != b-1:
                ends.append(b-1)
            begins = [first, *[q+1 for q in ends[:-1]]]
            entries = [(q-length+1, q, begin, q+1-begin == period,
                        "none" if q+1-begin == period else "first" if i == 0 else "tail")
                       for i, (q, begin) in enumerate(zip(ends, begins))]
        for start, q, begin, complete, partial in entries:
            rows.append(dict(segment_id=sid, window_start=start, window_end_exclusive=q+1,
                q=q, emit_start=begin, emit_end_exclusive=q+1, complete_report=complete, partial_kind=partial))
    return rows


def close_error(left, right, *, rtol, atol, label):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    require(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(), f"Invalid {label} arrays")
    error = np.abs(left-right)
    allowed = atol + rtol*np.abs(right)
    require(np.all(error <= allowed), f"{label} exceeds tolerance: max_abs={error.max():g}, max_scaled={(error/allowed).max():g}")
    return dict(max_abs=float(error.max(initial=0)), max_scaled=float((error/allowed).max(initial=0)), rtol=rtol, atol=atol)


def check_components(values, truth=None):
    shape = values["energy"].shape
    require(shape[-1] == TARGETS, "Wrong target width")
    for name in POINT_COMPONENTS:
        array = values[name]
        require(array.shape == shape and array.dtype == np.float32 and np.isfinite(array).all(), f"Invalid {name} shape/dtype/value")
        if name != "mean_prediction":
            require(np.all(array >= 0), f"Negative {name}")
    decomposition = close_error(values["energy"], values["mean_error_energy"].astype(np.float64) + values["prediction_variance"],
        rtol=5e-7, atol=1e-7, label="saved-float32 residual decomposition")
    expected_joint = values["energy"] + np.float32(.05)*values["frequency_energy"]
    require(np.array_equal(values["joint_energy"], expected_joint), "Stored JOINT is not the declared float32 formula")
    ideal_joint = values["energy"].astype(np.float64) + .05*values["frequency_energy"].astype(np.float64)
    result = dict(decomposition=decomposition,
        joint_storage_rounding_max_abs=float(np.abs(values["joint_energy"].astype(np.float64)-ideal_joint).max(initial=0)))
    if truth is not None:
        expected_mean_error = (np.asarray(truth, dtype=np.float64) - values["mean_prediction"].astype(np.float64))**2
        result["rounded_mean_prediction_error"] = close_error(values["mean_error_energy"], expected_mean_error,
            rtol=2e-5, atol=2e-6, label="mean prediction residual after float32 storage")
    return result


class WindowObserver:
    """Observe existing predictions without changing inputs/results or drawing again."""
    def __init__(self, original, record, timestamps, segments, draws, batch_size):
        self.original, self.record = original, record
        self.draws, self.batch_size = draws, batch_size
        self.plans = {mode: independent_schedule(segments, mode) for mode in ("offline", "R128", "R256")}
        self.destinations = {}
        for mode, rows in self.plans.items():
            for index, row in enumerate(rows):
                self.destinations.setdefault(row["window_start"], []).append((mode, index, row))
        self.by_timestamp = {int(timestamps[start].astype("datetime64[ns]").astype(np.int64)): start for start in self.destinations}
        require(len(self.by_timestamp) == len(self.destinations), "Window timestamp identity duplicated")
        self.expected = {mode: {name: np.full((len(rows), TARGETS) if name.startswith("rank_") else (len(rows),), np.nan, np.float64)
            for _, score, rank in SCORES for name in (score, rank)} for mode, rows in self.plans.items()}
        self.visited = set(); self.batch_checks = []

    def __call__(self, model, windows, identities, seed, **kwargs):
        require(seed == 9001 and kwargs["draws"] == self.draws and kwargs["batch_size"] == self.batch_size, "Unexpected prediction settings")
        require(windows.shape == (len(identities), LENGTH, 29), "Pilot window input shape differs")
        starts = []
        for record, timestamp in identities:
            require(record == self.record and timestamp in self.by_timestamp, "Prediction left declared validation windows")
            start = self.by_timestamp[timestamp]
            require(start not in self.visited, "Same unique window inferred more than once")
            self.visited.add(start); starts.append(start)
        result = self.original(model, windows, identities, seed, **kwargs)
        self.batch_checks.append(check_components(result, windows[:, :, :TARGETS]))
        for index, start in enumerate(starts):
            for mode, row_index, row in self.destinations[start]:
                emitted = slice(row["emit_start"]-start, row["emit_end_exclusive"]-start)
                for component, score, rank in SCORES:
                    values = np.asarray(result[component][index], dtype=np.float64)
                    self.expected[mode][score][row_index] = np.max(np.mean(values[emitted], axis=1))
                    self.expected[mode][rank][row_index] = np.mean(values[-64:], axis=0)
        return result

    def finish(self):
        require(self.visited == set(self.destinations), "Some legal validation windows were not inferred")
        require(all(np.isfinite(array).all() for values in self.expected.values() for array in values.values()), "Unfilled expected score/rank")
        return dict(unique_windows=len(self.visited), batches=len(self.batch_checks),
            decomposition_max_abs=max(row["decomposition"]["max_abs"] for row in self.batch_checks),
            decomposition_max_scaled=max(row["decomposition"]["max_scaled"] for row in self.batch_checks),
            rounded_mean_error_max_abs=max(row["rounded_mean_prediction_error"]["max_abs"] for row in self.batch_checks),
            joint_storage_rounding_max_abs=max(row["joint_storage_rounding_max_abs"] for row in self.batch_checks))


def load_prediction(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def audit_arrays(values, plan, timestamps, segments, mode, expected):
    indices = np.concatenate([np.arange(row["emit_start"], row["emit_end_exclusive"]) for row in plan])
    available = np.concatenate([np.full(row["emit_end_exclusive"]-row["emit_start"], row["q"], np.int64) for row in plan])
    require(np.array_equal(values["row_index"], indices) and np.all(np.diff(indices) > 0), f"{mode}: omitted/duplicate/out-of-order emitted points")
    require(np.array_equal(values["available_at"], available), f"{mode}: score availability differs")
    require(np.all(available >= indices), f"{mode}: future support violation")
    independent_rows = np.concatenate([np.arange(a if mode == "offline" else a+LENGTH-1, b)
        for a,b in segments if b-a >= LENGTH])
    require(np.array_equal(indices, independent_rows), f"{mode}: full eligible split support not covered")
    for name in ("segment_id", "window_start", "window_end_exclusive", "emit_start", "emit_end_exclusive", "q", "complete_report", "partial_kind"):
        require(np.array_equal(values[name], np.asarray([row[name] for row in plan])), f"{mode}: {name} differs")
    require(np.array_equal(values["time_ns"], timestamps[indices].astype("datetime64[ns]").astype(np.int64)), "Point timestamps differ")
    require(np.array_equal(values["report_time_ns"], timestamps[values["q"]].astype("datetime64[ns]").astype(np.int64)), "Release timestamps differ")
    checks = check_components(values)
    for _, score, rank in SCORES:
        for key in (score, rank):
            require(values[key].dtype == np.float64 and values[key].shape == expected[key].shape and np.isfinite(values[key]).all(), f"{key}: invalid stored reduction")
            require(np.array_equal(values[key], expected[key]), f"{mode}/{key}: saved reduction differs from independent float64 audit")
    # Recompute report maxima once more using only persisted point components.
    offset = 0
    for i, row in enumerate(plan):
        count = row["emit_end_exclusive"]-row["emit_start"]
        for component, score, _ in SCORES:
            reference = np.mean(values[component][offset:offset+count].astype(np.float64), axis=1).max()
            require(values[score][i] == reference, f"{mode}: stored-point report maximum differs")
        offset += count
    return dict(points=len(indices), reports=len(plan), complete_reports=int(values["complete_report"].sum()),
                first_partials=int((values["partial_kind"] == "first").sum()), tail_partials=int((values["partial_kind"] == "tail").sum()),
                exact_float64_reductions=True, full_eligible_support=True, **checks)


def evaluator_sentinel(values, mode, targets, segments, n):
    try:
        from .evaluate import evaluate_offline, evaluate_reports
    except ImportError:
        from evaluate import evaluate_offline, evaluate_reports
    labels = np.zeros(n, dtype=bool)  # generated normal markers, never a label file
    if mode == "offline":
        result = evaluate_offline(values, labels, [], targets, math.inf, segments)
        require(result["point"]["points"] == len(values["row_index"]) and result["point"]["normal_fpr"] == 0,
                "Fixed infinity sentinel did not produce zero point alarms")
        require(result["point"]["ap"] is None, "All-normal sentinel acquired an attack AP")
    else:
        result = evaluate_reports(values, labels, [], targets, math.inf, segments)
        burden = result["burden"]
        require(burden["reports"] == len(values["q"]) and burden["positive_reports"] == 0
                and burden["new_episodes_during_normal"] == 0 and burden["held_alarm_normal_points"] == 0,
                "Fixed infinity sentinel did not produce zero report alarms")
    require(not result["events"] and not result["readouts"], "Normal-only acceptance acquired event metrics")
    return dict(passed=True, threshold="fixed_positive_infinity_test_sentinel", derived_from_data=False,
                synthetic_all_normal_labels=True, events=0, empirical_thresholds_selected=0)


def validate_pilot(checkpoint, data):
    fit, status = read(checkpoint.parent / "fit.json"), read(checkpoint.parent / "status.json")
    require(status["status"] == "COMPLETED" and fit["updates"] == 2000, "L256 pilot did not complete its2000 updates")
    for key, expected in (("length", LENGTH), ("input", "B"), ("mask", "frequency"), ("access", "ordinary"), ("seed", 9001)):
        require(fit[key] == expected, f"Acceptance requires the existing normal pilot: {key}")
    require(fit["normal_only"] is True and fit["attack_arrays_read"] is False, "Pilot fit was not normal-only")
    require(checkpoint.name == fit["best_checkpoint"] and sha(checkpoint) == fit["best_checkpoint_sha256"], "Use the pilot's unchanged normal-selected best checkpoint")
    require(sha(data / "manifest.json") == fit["contract"]["data_manifest_sha256"], "Prepared data differs from pilot")
    return fit


def run(args):
    import torch
    try:
        from . import predict
        from .data import split_segments
    except ImportError:
        import predict
        from data import split_segments
    data, checkpoint, out = args.data_dir.resolve(), args.checkpoint.resolve(), args.out.resolve()
    require(not out.exists(), "Acceptance output exists; preserve it and use a fresh directory")
    fit = validate_pilot(checkpoint, data)
    require(args.device.startswith("cuda") and torch.cuda.is_available(), "Actual acceptance requires an allocated CUDA device")
    if os.environ.get("SLURM_JOB_ID"):
        require(bool(os.environ.get("CUDA_VISIBLE_DEVICES")), "Slurm GPU visibility is missing")
    out.mkdir(parents=True)
    started = time.perf_counter(); manifest = read(data / "manifest.json")
    source_sha = {name: sha(HERE / name) for name in SOURCES}
    normal_input_sha = {f"{record}/{name}": manifest["array_sha256"][f"{record}/{name}"]
                        for record in RECORDS for name in ("B.npy", "timestamps.npy")}
    for relative, expected in normal_input_sha.items():
        require(sha(data / relative) == expected, f"Prepared normal input differs: {relative}")
    declaration = dict(status="FROZEN", scope="normal_validation_acceptance_only", records=list(RECORDS), split="validation",
        length=LENGTH, cadences=[128,256], draws=args.draws, model_batch_size=args.batch_size, window_batch_size=args.batch_size,
        pilot_sha256=sha(checkpoint), fit_sha256=sha(checkpoint.parent / "fit.json"), data_manifest_sha256=sha(data / "manifest.json"),
        source_sha256=source_sha, normal_input_sha256=normal_input_sha,
        joint_storage_formula="float32(TIME + float32(0.05) * FREQ)",
        secondary_joint_formula="float64(TIME) + 0.05 * float64(FREQ), identically in normal calibration and evaluation",
        joint_rounding_audit="record storage-versus-recomputation difference; no score or threshold change",
        empirical_thresholds_selected=0, calibration_arrays_scored=False,
        attack_arrays_read=False, label_files_read=False, extra_gpu_forward_passes=0,
        sentinel="constant +infinity for evaluator arithmetic only")
    write(out / "input_freeze.json", declaration)
    write(out / "status.json", dict(status="RUNNING", records=list(RECORDS), split="validation"))
    summaries, products = {}, {}
    try:
        for record in RECORDS:
            timestamps = np.load(data / record / "timestamps.npy", mmap_mode="r", allow_pickle=False)
            segments = split_segments(manifest, record, "validation")
            original = predict.predict_with_diagnostics
            observer = WindowObserver(original, record, timestamps, segments, args.draws, args.batch_size)
            predict.predict_with_diagnostics = observer
            try:
                prediction = predict.run(SimpleNamespace(data_dir=str(data), checkpoint=str(checkpoint), record=record,
                    split="validation", out=str(out / "predictions"), device=args.device, draws=args.draws,
                    batch_size=args.batch_size, window_batch_size=args.batch_size, mode="both", periods=[128,256],
                    threads=args.threads, freeze=str(out / "input_freeze.json"), resume=False))
            finally:
                predict.predict_with_diagnostics = original
            window_checks = observer.finish()
            require(prediction["status"] == "COMPLETED" and prediction["label_arrays_read"] is False, "Prediction did not complete normally")
            require(prediction["contract"]["record"] == record and prediction["contract"]["split"] == "validation", "Record/split changed")
            require(prediction["contract"]["input_sha256"] == {key:value for key,value in normal_input_sha.items() if key.startswith(record+"/")},
                    "Predictor did not authenticate the declared normal input bytes")
            require(prediction["diagnostics"]["unique_windows"] == window_checks["unique_windows"], "Unique forward count differs")
            require(prediction["diagnostics"]["window_draw_forwards"] == window_checks["unique_windows"]*args.draws, "Unexpected additional GPU views/forwards")
            current = {}
            offline = load_prediction(out / "predictions" / f"{record}_validation_offline.npz")
            for mode in ("offline", "R128", "R256"):
                path = out / "predictions" / f"{record}_validation_{mode}.npz"
                values = offline if mode == "offline" else load_prediction(path)
                current[mode] = audit_arrays(values, observer.plans[mode], timestamps, segments, mode, observer.expected[mode])
                current[mode]["evaluator_sentinel"] = evaluator_sentinel(values, mode, manifest["targets"], segments, len(timestamps))
                if mode == "R256":
                    indices = np.searchsorted(offline["row_index"], values["row_index"])
                    require(np.array_equal(offline["row_index"][indices], values["row_index"]), "R=L is not a subset of offline support")
                    for name in (*POINT_COMPONENTS, "available_at", "time_ns"):
                        require(np.array_equal(offline[name][indices], values[name]), f"R=L identity failed: {name}")
                    current[mode]["offline_identity_exact"] = True
                products[str(path.relative_to(out))] = sha(path)
                if mode != "offline":
                    del values
            del offline
            for artifact in prediction["artifacts"]:
                require(products[f"predictions/{artifact['path']}"] == artifact["sha256"], "Prediction artifact changed after writing")
            record_manifest = out / "predictions" / f"{record}_validation_prediction_manifest.json"
            products[str(record_manifest.relative_to(out))] = sha(record_manifest)
            summaries[record] = dict(window_checks=window_checks, outputs=current,
                inference_seconds=prediction["diagnostics"]["inference_seconds"], gpu_peak_allocated_bytes=prediction["peak_gpu_bytes"],
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            write(out / f"{record}_checks.json", summaries[record])
            products[f"{record}_checks.json"] = sha(out / f"{record}_checks.json")
            print(json.dumps(dict(record=record, status="PASSED", unique_windows=window_checks["unique_windows"],
                  gpu_peak_allocated_bytes=prediction["peak_gpu_bytes"])), flush=True)
        require(source_sha == {name: sha(HERE / name) for name in SOURCES}, "Source changed during acceptance")
        products["input_freeze.json"] = sha(out / "input_freeze.json")
        result = dict(status="COMPLETED", acceptance="PASSED", scope=declaration["scope"], records=summaries,
            input_freeze_sha256=products["input_freeze.json"], source_sha256=source_sha, output_sha256=products,
            elapsed_seconds=time.perf_counter()-started, hostname=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__, gpu=torch.cuda.get_device_name(),
            gpu_total_bytes=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            no_calibration_selection=True, no_attack_arrays=True, no_label_files=True, no_extra_gpu_matrix=True)
        write(out / "acceptance.json", result)
        write(out / "status.json", dict(status="COMPLETED", acceptance="PASSED", acceptance_sha256=sha(out / "acceptance.json")))
        return result
    except Exception:
        write(out / "status.json", dict(status="FAILED", elapsed_seconds=time.perf_counter()-started,
            finished_records=list(summaries), traceback=traceback.format_exc(), no_attack_arrays=True, no_label_files=True))
        raise


def self_test():
    try:
        from .evaluate import offline_schedule, report_schedule
    except ImportError:
        from evaluate import offline_schedule, report_schedule
    segments = [(3, 260), (400, 912), (1000, 1100), (1200, 1801)]
    for mode in ("offline", "R128", "R256"):
        expected = independent_schedule(segments, mode)
        actual = offline_schedule(segments,LENGTH) if mode == "offline" else report_schedule(segments,LENGTH,int(mode[1:]))
        normalized = [{**{name:row[name] for name in expected[0] if name != "q"}, "q":row["available_at"]} for row in actual]
        require(normalized == expected, "Independent first/tail/gap schedule reconstruction differs")
    values = dict(energy=np.ones((2,256,15),np.float32), mean_prediction=np.zeros((2,256,15),np.float32),
        mean_error_energy=np.ones((2,256,15),np.float32), prediction_variance=np.zeros((2,256,15),np.float32),
        frequency_energy=np.full((2,256,15),2,np.float32))
    values["joint_energy"] = values["energy"] + np.float32(.05)*values["frequency_energy"]
    check_components(values,np.ones((2,256,15),np.float32))
    values["prediction_variance"][0,0,0] = 1
    try:
        check_components(values)
    except AssertionError:
        pass
    else:
        raise AssertionError("Broken decomposition accepted")
    # A float32 cast of a target mean can erase a genuine strict exceedance.
    row = np.ones(15,np.float32); row[-1] = np.nextafter(np.float32(1),np.float32(np.inf))
    precise = row.astype(np.float64).mean(); rounded = float(np.float32(precise))
    require(precise > (precise+rounded)/2 and not rounded > (precise+rounded)/2, "Precision fixture no longer discriminates")
    return dict(status="PASSED", data_origin="synthetic_fixture", checks=["independent_gap_first_tail_schedule",
        "finite_float32_components", "decomposition_and_joint_formula", "broken_decomposition_rejected", "float64_strict_boundary_regression"],
        gpu_forwards=0, actual_data_read=False, thresholds_selected=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--draws", type=int, choices=(8,16), default=8)
    parser.add_argument("--batch-size", type=int, choices=(8,16,32), default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
    else:
        require(all(value is not None for value in (args.data_dir,args.checkpoint,args.out)), "data-dir/checkpoint/out required")
        result = run(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
