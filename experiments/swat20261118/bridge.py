"""Freeze all bridge checkpoints, run native label inference, and report four cells.

Training has a separate immutable source contract in bridge_core.py. This module
never retrains a reference or turns the label threshold into normal calibration.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import textwrap
import time
import traceback
from types import SimpleNamespace

from . import bridge_core as core

METRICS = ("affiliation_f1", "f1")


def metadata_parent(job_name):
    parent_argv = [x.decode() for x in Path(f"/proc/{os.getppid()}/cmdline").read_bytes().split(b"\0") if x]
    own_argv = [x.decode() for x in Path("/proc/self/cmdline").read_bytes().split(b"\0") if x]
    script = any(Path(x).name == "job.py" for x in parent_argv)
    module = any(parent_argv[i:i+2] == ["-m", "experiments.redesign20261118.job"] for i in range(len(parent_argv)-1))
    core.require(script or module, "metadata stage must be a direct child of the frozen job wrapper")
    core.require(parent_argv[parent_argv.index("--name")+1] == job_name, "metadata wrapper name differs")
    path = core.ROOT / "results/redesign20261118/jobs" / job_name / "receipt.json"
    receipt = core.read(path)
    core.require(receipt.get("status") == "RUNNING" and receipt["pid"] == os.getppid()
                 and receipt["name"] == job_name and receipt["gpu"] == "cpu" and receipt["threads"] == 2
                 and receipt["command"] == own_argv and receipt["cuda_visible_devices"] == ""
                 and all(os.environ.get(k) == "2" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")),
                 "metadata direct-wrapper PID/device/thread/argv receipt mismatch")
    return dict(name=job_name,pid=os.getppid(),receipt_path=str(path))


def completed_job(path, identity):
    row = core.read(path)
    core.require(row.get("status") == "COMPLETED" and row.get("exit_code") == 0,
                 "predecessor outer job did not complete successfully")
    core.require(row["threads"] == 2 and identity in row["command"], "predecessor job identity/threads differ")
    return core.artifact(path)


def accepted_fit(plan, row):
    folder = Path(plan["out"]) / "fits" / row["id"]
    meta, status = core.read(folder / "fit.json"), core.read(folder / "status.json")
    for value in (meta, status):
        core.require(value.get("status") == "COMPLETED" and all(value[k] == row[k] for k in row),
                     "new fit identity or terminal state does not match the frozen grid")
        core.require(value["sources"] == plan["sources"] and value["new_test_forward"] is False,
                     "new fit source/test barrier differs")
        core.verify_artifact(value["plan"])
        core.require(value["plan"]["path"] == str(Path(plan["out"]) / "plan.json"), "fit belongs to a different plan")
    core.require(meta["selected_attempt"] == status["selected_attempt"] and meta["attempts"] == status["attempts"],
                 "fit/control receipts disagree")
    attempts = meta["attempts"]
    core.require([a["sampler"] for a in attempts] in (["released"], ["released", "stable"]), "undeclared sampler attempt")
    for index, item in enumerate(attempts):
        core.verify_artifact(item["receipt"])
        value = core.read(item["receipt"]["path"])
        if index < len(attempts)-1:
            core.require(value.get("status") == "FAILED" and value.get("exception_type") == "MaskSamplerNonfinite",
                         "stable restart was not triggered by the predeclared numerical failure")
        else:
            core.require(value.get("status") == "COMPLETED", "selected native fit did not complete")
    selected = Path(meta["selected_attempt"])
    core.require(selected.parent == folder and selected.name == attempts[-1]["sampler"], "selected attempt escaped its identity")
    native = core.read(selected / "fit.json")
    core.require(native["config"] == plan["config"] and native["dataset"] == plan["dataset"], "native fit config/data changed")
    for item in native["artifacts"]:
        core.verify_artifact(item)
    history = [json.loads(line) for line in (selected / "history.jsonl").read_text().splitlines()]
    validation = [json.loads(line) for line in (selected / "validation.jsonl").read_text().splitlines()]
    core.require(history == native["audit"]["epochs"] and len(history) == len(validation) and 1 <= len(history) <= 5,
                 "normal validation history is incomplete")
    core.require(all(h["validation"] == v["loss"] for h, v in zip(history, validation)), "two normal validation records differ")
    best, patience_counter = float("inf"), 0
    for index, value in enumerate(validation):
        if value["loss"] > best:
            patience_counter += 1
        else:
            best, patience_counter = value["loss"], 0
        core.require(value["best"] == best, "native running best does not match validation history")
        core.require(patience_counter < 3 or index == len(validation)-1, "training continued beyond native early stop")
    core.require(len(validation) == 5 or patience_counter == 3, "fit ended before budget without native early stopping")
    best_epoch = max(i+1 for i, v in enumerate(validation) if v["loss"] == best)
    core.require(validation[-1]["best"] == best, "best checkpoint trace is not native minimum validation")
    updates = 6185 * len(history)
    expected_mask = (updates + 99)//100 if row["update"] == "current" else 61*len(history)
    core.require(native["audit"]["model_updates"] == updates and native["audit"]["mask_updates"] == expected_mask,
                 "completed optimizer budgets do not follow the declared rule")
    phase_name = "current_mask_step" if row["update"] == "current" else "released_accumulated_mask_step_before_backward"
    starts = [x["model_updates"] for x in native["audit"]["phase_trace"] if x["event"] == phase_name]
    expected_starts = (list(range(0, updates, 100)) if row["update"] == "current" else
                       [epoch*6185 + batch-1 for epoch in range(len(history)) for batch in range(100, 6186, 100)])
    core.require(starts == expected_starts, "actual mask phase positions differ from the frozen timing")
    files = [core.artifact(folder / name) for name in ("fit.json", "status.json")]
    files += [core.artifact(selected / name) for name in
              ("fit.json", "status.json", "checkpoint.pt", "scaler.pkl", "inference_rng.pt", "history.jsonl", "validation.jsonl")]
    return dict(**row, path=str(selected), sampler=native["sampler"], origin="new_bridge_fit",
                best_validation=best, selected_epoch=best_epoch, updates=updates, mask_updates=expected_mask,
                files=files, outer_job=completed_job(meta["parent_job"]["receipt_path"], row["id"]),
                training_gpu=native["gpu"], training_environment=native["environment"],
                failed_attempts=[a for a in attempts if a["status"] == "FAILED"])


def require_checkpoint_rows(rows):
    core.require(len(rows) == 12 and {r["id"] for r in rows} == {r["id"] for r in core.identities()},
                 "all twelve bridge identities are required before new test inference")
    core.require(sum(r["reused"] for r in rows) == 3, "exactly three released/released references are required")
    for row in rows:
        identity = next(r for r in core.identities() if r["id"] == row["id"])
        core.require(all(row[k] == v for k, v in identity.items()), "checkpoint identity was relabeled")
    core.require(len({r["path"] for r in rows}) == 12, "checkpoint directories must be distinct")


def stage_sources():
    return {**core.sources(), str(Path(__file__).resolve().relative_to(core.ROOT)): core.sha(__file__)}


def freeze_checkpoints(args):
    parent = metadata_parent(args.job_name)
    plan = core.validate_plan(args.plan, data=True)
    out = Path(plan["out"]) / "checkpoint_freeze.json"
    core.require(not out.exists(), "checkpoint freeze is immutable")
    from experiments.redesign20261118 import historical_official
    registry = historical_official.validate_registry(plan["official_freeze"]["path"])
    reused = core.reuse_rows(registry, core.read(plan["official_suite"]["path"]))
    core.require(reused == plan["reused"], "reference metrics/provenance changed after the pre-fit plan")
    rows = []
    for identity in plan["identities"]:
        if identity["reused"]:
            ref = next(r for r in reused if r["id"] == identity["id"])
            folder = Path(ref["frozen"]["path"])
            files = [core.artifact(folder / name) for name in ("checkpoint.pt", "scaler.pkl", "inference_rng.pt")]
            files += ref["evidence"]
            rows.append(dict(**identity, path=str(folder), origin=ref["official"]["origin"], sampler="released",
                             files=files, reference=ref))
        else:
            rows.append(accepted_fit(plan, identity))
    require_checkpoint_rows(rows)
    receipt = dict(schema_version=1, status="FROZEN", kind="swat_bridge_complete_checkpoint_block",
                   created_utc=core.now(), parent_job=parent, plan=core.artifact(args.plan), sources=stage_sources(), rows=rows,
                   allow_new_test_forward=True, new_fits=9, reused_fits=3,
                   numeric_threshold_not_yet_observed=True, frozen_threshold_rule=core.design()["threshold"],
                   independent_normal_calibration=False, original_reference_values_preserved=True)
    core.write(out, receipt)
    commands = [dict(id=row["id"], threads=2, command=[sys.executable, "-m", "experiments.swat20261118.bridge", "evaluate",
                 "--freeze", str(out), "--id", row["id"], "--threads", "2"])
                for row in rows if not row["reused"]]
    core.write(Path(plan["out"]) / "evaluation_commands.json", dict(checkpoint_freeze=core.artifact(out), tasks=commands))
    print(json.dumps(dict(status="FROZEN", identities=12, new=9, reused=3, receipt=core.artifact(out))), flush=True)


def validate_freeze(path):
    frozen = core.read(path)
    core.require(frozen.get("kind") == "swat_bridge_complete_checkpoint_block" and frozen.get("status") == "FROZEN"
                 and frozen.get("allow_new_test_forward") is True, "full bridge checkpoint gate is missing")
    require_checkpoint_rows(frozen["rows"])  # Before constructing any test model.
    core.verify_artifact(frozen["plan"])
    plan = core.validate_plan(frozen["plan"]["path"], data=True)
    core.require(frozen["sources"] == stage_sources() and frozen["frozen_threshold_rule"] == core.design()["threshold"],
                 "bridge inference source or threshold protocol changed after freeze")
    for row in frozen["rows"]:
        for item in row["files"]:
            core.verify_artifact(item)
        if not row["reused"]:
            core.verify_artifact(row["outer_job"])
    return frozen, plan


def captured_detector(native, output):
    """Only save native intermediate arrays; never recompute an inference pass."""
    import numpy as np
    output = Path(output)
    source = textwrap.dedent(inspect.getsource(native))
    anchors = [
        ("    train_energy = np.array(attens_energy)\n",
         "    train_energy = np.array(attens_energy)\n    _bridge_save_energy('threshold_train_energy.npy', train_energy)\n"),
        ("    combined_energy = np.concatenate([train_energy, test_energy], axis=0)\n",
         "    _bridge_save_energy('threshold_test_energy.npy', test_energy)\n"
         "    combined_energy = np.concatenate([train_energy, test_energy], axis=0)\n"),
        ("        threshold = np.percentile(combined_energy, 100 - ratio)\n",
         "        threshold = np.percentile(combined_energy, 100 - ratio)\n"
         "        _bridge_save_threshold(ratio, threshold, combined_energy)\n"),
    ]
    captured = {"arrays": {}, "thresholds": {}}
    def save_energy(name, values):
        core.require(values.ndim == 1 and np.isfinite(values).all(), "nonfinite native threshold input")
        np.save(output / name, values)
        captured["arrays"][name] = dict(points=len(values), dtype=str(values.dtype), artifact=core.artifact(output / name))
    def save_threshold(ratio, threshold, values):
        core.require(np.isfinite(threshold), "nonfinite native label threshold")
        captured["thresholds"][str(float(ratio))] = dict(anomaly_ratio_percent=float(ratio),
                    percentile=float(100-ratio), threshold=float(threshold),
                    threshold_dtype=str(np.asarray(threshold).dtype), strict_exceedance=True,
                    combined_points=len(values), percentile_method="native numpy default linear",
                    numerical_threshold_uses_test_inputs=True, threshold_uses_test_labels=False)
    for old, new in anchors:
        core.require(source.count(old) == 1, "native label capture anchor changed")
        source = source.replace(old, new)
    namespace = dict(native.__globals__, _bridge_save_energy=save_energy, _bridge_save_threshold=save_threshold)
    exec(compile(source, "<frozen-bridge-native-label-capture>", "exec"), namespace)
    return namespace[native.__name__], captured, source


def evaluate(args):
    # Validation deliberately precedes data slicing/model construction/test forward.
    frozen, plan = validate_freeze(args.freeze)
    selected = [r for r in frozen["rows"] if r["id"] == args.id and not r["reused"]]
    core.require(len(selected) == 1 and args.threads == 2, "only one frozen NEW identity can be evaluated")
    row, parent = selected[0], core.job_parent(args.id)
    import numpy as np
    import pandas as pd
    import torch
    from experiments.swat20261118 import bridge_runtime
    from experiments.redesign20261118 import historical_official
    from ts_benchmark.baselines.utils import anomaly_detection_data_provider
    torch.set_num_threads(2)
    core.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one visible GPU is required")
    folder = Path(row["path"])
    out = Path(plan["out"]) / "evaluations" / row["id"]
    out.mkdir(parents=True, exist_ok=False)
    status = dict(status="RUNNING", id=args.id, started_utc=core.now(), parent_job=parent,
                  freeze=core.artifact(args.freeze), source_sha256=stage_sources(),
                  identity=row, environment=core.versions(), gpu=torch.cuda.get_device_name(0),
                  independent_normal_calibration=False, all_twelve_checkpoints_verified=True)
    core.write(out / "status.json", status)
    started = time.perf_counter()
    try:
        publisher = core.official()
        module = core.importlib.import_module("ts_benchmark.baselines.catch.CATCH")
        audit = bridge_runtime.TrainingAudit(row["update"])
        with bridge_runtime.patched_native(module, row["attention"], row["update"], row["sampler"], audit):
            model = module.CATCH(**plan["config"])
            model.model = module.CATCHModel(model.config).cuda()
            checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
            core.require(all(torch.isfinite(x).all() for x in checkpoint.values()), "nonfinite selected checkpoint")
            model.model.load_state_dict(checkpoint, strict=True)
            model.early_stopping = SimpleNamespace(check_point=checkpoint)
            with (folder / "scaler.pkl").open("rb") as stream:
                model.scaler = pickle.load(stream)
            train, manifest = publisher.normal_frame()
            fit_frame = pd.DataFrame(model.scaler.transform(train.iloc[:396000]), columns=train.columns)
            model.train_data_loader = anomaly_detection_data_provider(fit_frame, batch_size=64, win_size=192, step=1, mode="train")
            data = np.load(publisher.CACHE / "features.npy", mmap_mode="r")
            test = pd.DataFrame(data[495000:], columns=manifest["columns"])
            detector, capture, executed = captured_detector(module.CATCH.detect_label, out)
            (out / "detect_label.executed.py").write_text(executed)
            rng = torch.load(folder / "inference_rng.pt", weights_only=True)
            torch.cuda.reset_peak_memory_stats()
            torch.set_rng_state(rng["cpu"])
            torch.cuda.set_rng_state_all(rng["cuda"])
            decisions, scores = detector(model, test)
        core.require(len(scores) == 449856 and np.isfinite(scores).all(), "native test support or finite score condition changed")
        labels = np.load(publisher.CACHE / "labels.npy", mmap_mode="r")[495000:]
        core.require(len(labels) == 449919 and int(labels.sum()) == 54621, "native SWaT label support changed")
        predictions = np.pad(decisions[3.0], (0, len(labels)-len(scores)))
        metrics = historical_official.native_metrics("label", scores, labels, predictions)
        np.save(out / "test_scores.npy", scores)
        np.save(out / "published_predictions.npy", predictions)
        core.write(out / "threshold.json", capture)
        core.write(out / "published_metrics.json", metrics)
        status.update(status="COMPLETED", ended_utc=core.now(), seconds=time.perf_counter()-started,
                      peak_gpu_bytes=torch.cuda.max_memory_allocated(), metrics=metrics,
                      new_test_forward=True, original_reference_values_preserved=True,
                      artifacts=[core.artifact(out / name) for name in
                                 ("threshold_train_energy.npy", "threshold_test_energy.npy", "test_scores.npy",
                                  "published_predictions.npy", "threshold.json", "published_metrics.json", "detect_label.executed.py")])
        core.write(out / "evaluation_receipt.json", status)
        core.write(out / "status.json", status, exclusive=False)
        print(json.dumps(dict(status="COMPLETED", id=args.id, metrics=metrics, seconds=status["seconds"])), flush=True)
    except BaseException:
        status.update(status="FAILED", seconds=time.perf_counter()-started, traceback=traceback.format_exc())
        core.write(out / "status.json", status, exclusive=False)
        raise


def write_csv(path, rows):
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_values(rows):
    core.require(len(rows) == 12 and {r["id"] for r in rows} == {r["id"] for r in core.identities()}, "summary needs all twelve rows")
    index = {(r["attention"], r["update"], r["seed"]): r for r in rows}
    cells = []
    for attention in core.ATTENTION:
        for update in core.UPDATE:
            for metric in METRICS:
                values = [index[attention, update, seed][metric] for seed in core.SEEDS]
                cells.append(dict(attention=attention, update=update, metric=metric, n=3,
                                  mean=statistics.mean(values), sample_sd=statistics.stdev(values)))
    contrasts = {
        "strict_minus_released__released_update": [(1,"strict","released"),(-1,"released","released")],
        "strict_minus_released__current_update": [(1,"strict","current"),(-1,"released","current")],
        "current_minus_released__released_attention": [(1,"released","current"),(-1,"released","released")],
        "current_minus_released__strict_attention": [(1,"strict","current"),(-1,"strict","released")],
        "attention_update_interaction": [(1,"strict","current"),(-1,"released","current"),
                                          (-1,"strict","released"),(1,"released","released")],
    }
    paired, summary = [], []
    for contrast, terms in contrasts.items():
        for metric in METRICS:
            deltas = [sum(sign * index[a,u,seed][metric] for sign,a,u in terms) for seed in core.SEEDS]
            paired += [dict(contrast=contrast, metric=metric, seed=seed, difference=value,
                            reference2021_origin="historical admitted ORIGINAL; mixed training hardware")
                       for seed, value in zip(core.SEEDS, deltas)]
            for seeds, values, scope in ((core.SEEDS,deltas,"all_three_predeclared_primary"),
                                        (core.SEEDS[1:],deltas[1:],"fresh_3021_4021_provenance_sensitivity")):
                summary.append(dict(contrast=contrast, metric=metric, scope=scope, n=len(values),
                                    seeds=";".join(map(str,seeds)), mean=statistics.mean(values),
                                    sample_sd=statistics.stdev(values), positive=sum(v>0 for v in values),
                                    zero=sum(v==0 for v in values), negative=sum(v<0 for v in values)))
    return cells, paired, summary


def summarize(args):
    parent = metadata_parent(args.job_name)
    frozen, plan = validate_freeze(args.freeze)
    out = Path(plan["out"]) / "summary"
    core.require(not out.exists(), "preserve an existing bridge summary")
    rows, bound = [], [core.artifact(args.freeze)]
    for row in frozen["rows"]:
        if row["reused"]:
            ref = row["reference"]["official"]
            metrics = ref["metrics"]
            bound += row["reference"]["evidence"]
            provenance = dict(origin=ref["origin"], training_gpu=ref["training_gpu"],
                              archive_status=ref["archive_status"], replay_status=ref["replay_status"],
                              original_historical_metrics_used=ref["original_historical_metrics_used"],
                              replay_details=json.dumps(ref.get("replay_comparison"), sort_keys=True),
                              first_two_native_passes_saved=False, updates="", mask_updates="")
        else:
            folder = Path(plan["out"]) / "evaluations" / row["id"]
            receipt = core.read(folder / "evaluation_receipt.json")
            core.require(receipt["status"] == "COMPLETED" and receipt["id"] == row["id"]
                         and receipt["freeze"] == core.artifact(args.freeze), "new evaluation did not complete under this freeze")
            core.require(core.read(folder / "status.json")["status"] == "COMPLETED", "native evaluation status incomplete")
            for item in receipt["artifacts"]:
                core.verify_artifact(item)
            metrics = core.read(folder / "published_metrics.json")
            core.require(receipt["metrics"] == metrics, "evaluation receipt metrics differ")
            bound += [core.artifact(folder / "evaluation_receipt.json"),
                      completed_job(receipt["parent_job"]["receipt_path"], row["id"])] + receipt["artifacts"]
            provenance = dict(origin=row["origin"], training_gpu=row["training_gpu"], archive_status="not_applicable",
                              replay_status="not_applicable", original_historical_metrics_used=False,
                              replay_details="null", first_two_native_passes_saved=True,
                              updates=row["updates"], mask_updates=row["mask_updates"])
        core.require(metrics["zero_padded_tail_points"] == 63 and metrics["anomaly_ratio_percent"] == 3., "native label support/threshold changed")
        rows.append(dict(id=row["id"], attention=row["attention"], update=row["update"], seed=row["seed"],
                         sampler=row["sampler"], reused=row["reused"],
                         **{key: metrics[key] for key in METRICS}, test_points=449919,
                         positive_points=54621, positive_label_runs=35, zero_padded_tail_points=63, **provenance))
    cells, paired, paired_summary = summarize_values(rows)
    out.mkdir(parents=True)
    for name, values in (("per_seed", rows), ("cell_summary", cells), ("paired", paired), ("paired_summary", paired_summary)):
        write_csv(out / f"{name}.csv", values)
    note = """# SWaT label bridge\n\nAll four attention/update cells and three seed identities are retained.\nThe released/released baseline is reused; its 2021 primary row remains the admitted\nhistorical original and its A40 replay discrepancy remains explicit. The other\nnine rows use newly trained best-normal-validation checkpoints.\n\nThese are the native label profile's transductive 3% threshold and padded full\n449919-point support (54621 positives,35 positive label-runs,63 padded tail points).\nThey are not independent normal-calibration or HAI report-clock results.\nMean/sample SD and paired contrasts describe these identities, including mixed\ntraining provenance; they are not significance or pure seed-variance estimates.\nThis matrix does not test equivalence to the study model's synchronous Adam.\nOld references lack saved first-two-pass threshold energies; new rows save them.\n"""
    (out / "README.md").write_text(note)
    receipt = dict(status="COMPLETED", scope="swat_label_implementation_bridge", created_utc=core.now(),
                   identities=12, new_fits=9, reused_released_label=3, new_evaluations=9, parent_job=parent,
                   source_sha256=stage_sources(), checkpoint_freeze=core.artifact(args.freeze),
                   original_reference_values_preserved=True, independent_normal_calibration=False,
                   primary_metrics=list(METRICS), input_artifacts=bound,
                   artifacts=[core.artifact(out / name) for name in
                              ("per_seed.csv", "cell_summary.csv", "paired.csv", "paired_summary.csv", "README.md")])
    core.write(out / "receipt.json", receipt)
    print(json.dumps(dict(status="COMPLETED", receipt=core.artifact(out / "receipt.json"), identities=12)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freezing = sub.add_parser("freeze-checkpoints")
    freezing.add_argument("--plan", type=Path, required=True)
    freezing.add_argument("--job-name", required=True)
    evaluating = sub.add_parser("evaluate")
    evaluating.add_argument("--freeze", type=Path, required=True)
    evaluating.add_argument("--id", required=True)
    evaluating.add_argument("--threads", type=int, default=2)
    summary = sub.add_parser("summarize")
    summary.add_argument("--freeze", type=Path, required=True)
    summary.add_argument("--job-name", required=True)
    args = parser.parse_args()
    {"freeze-checkpoints":freeze_checkpoints, "evaluate":evaluate, "summarize":summarize}[args.command](args)


if __name__ == "__main__":
    main()
