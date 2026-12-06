"""One identity per command: freeze -> fit6 -> model freeze -> cal6 -> threshold freeze -> test6.

No task submission or queue changes occur here. The parent scheduler uses the
existing job.py wrapper. All six checkpoints and all twelve normal thresholds
must complete before any new test feature/label values are read.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import pickle
import resource
import sys
import time

import numpy as np
import pandas as pd

from .calibration_common import (ROOT, MODULE, SCOPE, SPEC, CACHE_SHA, RAW_SHA, require, utc,
    read, write, sha, descriptor, verify_descriptor, cells, config_for, source_freeze,
    source_hashes, final_main, verify_cache, load_freeze, cell_for, wrapper_guard,
    verify_job, outputs, verify_receipt, stage, metadata)


def support(start, end, length):
    require(0 <= start < end and length > 0, "Invalid support")
    windows = (end-start) // length
    require(windows > 0, "No full window")
    used = windows * length
    return dict(start=start, end_exclusive=end, length=length, windows=windows,
        scored_points=used, scored_end_exclusive=start+used,
        unscored_tail_points=end-start-used, stride=length, padding=False)


def threshold_decisions(scores, threshold):
    """Promote both operands: NumPy2 must not round float64 tau to score float32."""
    return np.asarray(scores, dtype=np.float64) > float(threshold)


def thresholds(scores):
    values = np.asarray(scores, dtype=np.float64)
    require(values.ndim == 1 and len(values) > 0 and np.isfinite(values).all(), "Invalid normal scores")
    return [dict(quantile=q, primary=q == .99, threshold=float(np.quantile(values, q, method="linear")),
        points=len(values), exceeded=int(np.sum(values > np.quantile(values, q, method="linear"))),
        observed_fraction=float(np.mean(values > np.quantile(values, q, method="linear"))),
        comparison="strict_greater", method="linear") for q in SPEC["quantiles"]]


def unique_descriptors(rows):
    by_path = {}
    for row in rows:
        if row["path"] in by_path:
            require(by_path[row["path"]] == row, "Conflicting artifact hashes")
        by_path[row["path"]] = row
    return [by_path[k] for k in sorted(by_path)]


def native_members(folder, receipt):
    return [descriptor(folder / "receipt.json"), verify_job(receipt["job"]),
        *[descriptor(folder / rel) for rel in receipt["output_sha256"]]]


def freeze(args):
    package = args.package_dir.resolve()
    require(not package.exists(), "Use a fresh package; never overwrite an existing freeze")
    job = wrapper_guard(args.job_name, "cpu")
    source = source_freeze(); main = final_main(args.main_receipt, full=True)
    cache = args.cache.resolve(); manifest = verify_cache(cache, raw=True)
    raw = np.load(cache / "features.npy", mmap_mode="r")
    labels = np.load(cache / "labels.npy", mmap_mode="r")
    require(raw.shape == (944919, 51) and labels.shape == (944919,), "Cache shape changed")
    require(not np.any(labels[:SPEC["normal_points"]]), "Normal split contains positive labels")
    # Test values are not accessed here; only full-file SHA and .npy headers are checked.
    package.mkdir(parents=True, exist_ok=False)
    value = dict(status="FROZEN", scope=SCOPE, fixture=False, created_utc=utc(), job=job,
        package=str(package), cache=str(cache), cache_sha256=CACHE_SHA, raw_sha256=RAW_SHA,
        data_manifest=manifest, main_receipt=main, source=source, spec=SPEC, cells=cells(),
        configs={p: config_for(p) for p in ("score", "label")}, new_test_values_read=False,
        prior_official_test_results_already_observed=True)
    write(package / "freeze.json", value)
    commands = []
    for name in ("fit", "calibrate", "evaluate"):
        for cell in cells():
            job_name = f"swat-{cell['id']}-{name}-v1"
            command = [sys.executable, "-B", "-m", MODULE, name, "--package-dir", str(package),
                "--id", cell["id"], "--job-name", job_name, "--threads", "2"]
            commands.append(dict(stage=name, id=cell["id"], job_name=job_name, command=command,
                resource="one assigned GPU and two CPU threads; root chooses concurrency/card"))
    for name in ("freeze-models", "freeze-tests"):
        job_name = f"swat-calibration-{name}-v1"
        commands.append(dict(stage=name, job_name=job_name, resource="CPU; two threads",
            command=[sys.executable, "-B", "-m", MODULE, name, "--package-dir", str(package),
                "--job-name", job_name, "--threads", "2"]))
    write(package / "commands.json", dict(freeze=descriptor(package / "freeze.json"), commands=commands,
        scheduling="No submissions here. Require every predecessor native+outer job COMPLETED/exit0.",
        fallback="No automatic retry. A preserved released FloatingPointError alone permits a new stable attempt/job."))
    return dict(freeze=descriptor(package / "freeze.json"), commands=descriptor(package / "commands.json"))


def rng_state():
    import torch
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    import torch
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


def tensor_state_finite(state):
    import torch
    return all(not (v.is_floating_point() or v.is_complex()) or torch.isfinite(v).all().item()
               for v in state.values())


@contextmanager
def training_adapter(module, folder, fit_bounds, validation_bounds, expected_rows):
    """Only replace the split provider and add nonrandom checkpoint/history recording.

    The released detect_fit loop, data loaders, losses, optimizer order and
    stochastic validation remain untouched. Exact ties retain the released last
    checkpoint, not a new tie-break rule.
    """
    original_split, original_stopping = module.train_val_split, module.EarlyStopping
    state = dict(split_calls=0, best_epoch=None, validation_seconds=None, history=[])
    def split(frame, ratio, seq_len):
        require(ratio == .8 and seq_len is None and len(frame) == expected_rows,
                "Released training split call changed")
        state["split_calls"] += 1
        a, b = fit_bounds; c, d = validation_bounds
        require(0 <= a < b <= c < d <= len(frame), "Overlapping or invalid normal split")
        return frame.iloc[a:b], frame.iloc[c:d]
    class RecordedStopping(original_stopping):
        def __call__(self, val_loss, model):
            if not np.isfinite(val_loss):
                raise FloatingPointError("Nonfinite released normal validation")
            epoch = len(state["history"]) + 1
            selected = self.best_score is None or -float(val_loss) >= self.best_score + self.delta
            super().__call__(val_loss, model)
            if selected:
                state["best_epoch"] = epoch
            row = dict(epoch=epoch, validation_mse=float(val_loss), best_mse=float(self.val_loss_min),
                selected=selected, best_epoch=state["best_epoch"], patience_counter=self.counter,
                early_stop=self.early_stop, validation_seconds=state["validation_seconds"])
            state["history"].append(row)
            with (folder / "validation.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        def save_checkpoint(self, val_loss, model):
            super().save_checkpoint(val_loss, model)
            if not tensor_state_finite(self.check_point):
                raise FloatingPointError("Nonfinite released selected checkpoint")
            import torch
            torch.save(self.check_point, folder / "best.pt")
    module.train_val_split, module.EarlyStopping = split, RecordedStopping
    try:
        yield state
    finally:
        module.train_val_split, module.EarlyStopping = original_split, original_stopping


def train_model(module, config, train, folder, fit_bounds, validation_bounds):
    import torch
    with training_adapter(module, folder, fit_bounds, validation_bounds, len(train)) as audit:
        class RecordedCATCH(module.CATCH):
            def detect_validate(self, loader, criterion):
                tick = time.perf_counter()
                result = super().detect_validate(loader, criterion)
                audit["validation_seconds"] = time.perf_counter()-tick
                return result
        model = RecordedCATCH(**config)
        model.detect_fit(train, None)
        require(audit["split_calls"] == 1 and audit["history"], "Split/selection recorder was bypassed")
        require(int(model.scaler.n_samples_seen_) == fit_bounds[1]-fit_bounds[0], "Scaler fitted on wrong support")
        require(tensor_state_finite(model.model.state_dict()), "Nonfinite terminal checkpoint")
        torch.save(model.model.state_dict(), folder / "terminal.pt")
        torch.save(rng_state(), folder / "post_training_rng.pt")
        with (folder / "scaler.pkl").open("wb") as stream:
            pickle.dump(model.scaler, stream)
        write(folder / "scaler_parameters.json", dict(mean=model.scaler.mean_.tolist(),
            var=model.scaler.var_.tolist(), scale=model.scaler.scale_.tolist(), n_samples=int(model.scaler.n_samples_seen_),
            fit_bounds=fit_bounds, constant_column_indices=np.flatnonzero(model.scaler.var_ == 0).tolist()))
        write(folder / "history.json", audit["history"])
        info = dict(config=vars(model.config), epochs=len(audit["history"]),
            train_batches_per_epoch=len(model.train_data_loader), validation_batches=len(model.valid_data_loader),
            train_windows=len(model.train_data_loader.dataset), validation_windows=len(model.valid_data_loader.dataset),
            updates=len(audit["history"])*len(model.train_data_loader), best_epoch=audit["best_epoch"],
            best_validation_mse=min(x["validation_mse"] for x in audit["history"]),
            parameter_count=sum(p.numel() for p in model.model.parameters()),
            optimizer="released accumulated-gradient mask step before current backward",
            fit_bounds=fit_bounds, validation_bounds=validation_bounds, terminal_is_audit_only=True)
        return model, info


def fit(frozen, cell, args):
    import torch
    from experiments.redesign20261118 import official
    from ts_benchmark.utils.random_utils import fix_random_seed
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Formal fit needs exactly one assigned GPU")
    torch.set_num_threads(2)
    parent = Path(frozen["package"]) / "fits" / cell["id"]
    if args.mode == "stable":
        failed = read(parent / "released/receipt.json")
        job = read(failed["job"]["path"])
        require(failed.get("status") == "FAILED" and failed.get("error", "").startswith("FloatingPointError(")
                and job.get("status") == "FAILED" and job.get("exit_code") != 0,
                "Stable attempt requires a preserved, finished released numerical failure")
    def body(folder):
        fix_random_seed(cell["seed"])
        raw = np.load(Path(frozen["cache"]) / "features.npy", mmap_mode="r")
        # No calibration/test feature values enter fitting or normal selection.
        train = pd.DataFrame(raw[:SPEC["validation"][1]], columns=frozen["data_manifest"]["columns"])
        module = official.module_for(args.mode)
        torch.cuda.reset_peak_memory_stats()
        model, info = train_model(module, frozen["configs"][cell["profile"]], train, folder,
                                  SPEC["fit"], SPEC["validation"])
        require(info["config"] == frozen["configs"][cell["profile"]], "Effective published config changed")
        info.update(cell=cell, mode=args.mode, independent_normal_calibration=True,
            seed_function="released fix_random_seed", gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            checkpoint_sha256={x: sha(folder / f"{x}.pt") for x in ("best", "terminal")},
            scaler_sha256=sha(folder / "scaler.pkl"), post_training_rng_sha256=sha(folder / "post_training_rng.pt"))
        write(folder / "fit.json", info)
        return {k: info[k] for k in ("cell", "mode", "epochs", "updates", "best_epoch", "best_validation_mse", "peak_gpu_bytes")}
    return stage(parent / args.mode, frozen, "fit", cell, args.job_name, "cuda",
        [descriptor(Path(frozen["package"]) / "freeze.json")], body)


def completed_fit(frozen, cell):
    parent = Path(frozen["package"]) / "fits" / cell["id"]
    candidates = [parent / m for m in ("released", "stable") if (parent / m / "receipt.json").is_file()
        and read(parent / m / "receipt.json").get("status") == "COMPLETED"]
    require(len(candidates) == 1, f"Expected one completed attempt: {cell['id']}")
    folder = candidates[0]; receipt = verify_receipt(folder / "receipt.json", frozen, "fit", cell)
    fit_info = read(folder / "fit.json"); history = read(folder / "history.json")
    require(fit_info["cell"] == cell and fit_info["config"] == frozen["configs"][cell["profile"]], "Fit identity/config mismatch")
    require(1 <= len(history) <= fit_info["config"]["num_epochs"], "Invalid epoch count")
    require([x["epoch"] for x in history] == list(range(1, len(history)+1)), "Missing validation history")
    best_epoch = max(x["epoch"] for x in history if x["validation_mse"] == min(y["validation_mse"] for y in history))
    require(fit_info["best_epoch"] == best_epoch and fit_info["epochs"] == len(history), "Released checkpoint selection changed")
    require(fit_info["updates"] == len(history) * fit_info["train_batches_per_epoch"], "Training budget mismatch")
    require(len(history) == fit_info["config"]["num_epochs"] or history[-1]["early_stop"], "Unfinished training")
    require(fit_info["fit_bounds"] == SPEC["fit"] and fit_info["validation_bounds"] == SPEC["validation"], "Normal support mismatch")
    return folder, receipt, fit_info


def write_metadata(path, frozen, name, job, records, members, extra):
    require(not path.exists(), f"Preserve existing metadata freeze: {path}")
    value = dict(status="FROZEN", scope=SCOPE, stage=name, created_utc=utc(), job=job,
        freeze_sha256=sha(Path(frozen["package"]) / "freeze.json"), source_sha256=frozen["source"]["sha256"],
        cells=records, members=unique_descriptors(members), **extra)
    write(path, value)
    return descriptor(path)


def freeze_models(frozen, args):
    job = wrapper_guard(args.job_name, "cpu"); records = []; members = []
    for cell in frozen["cells"]:
        folder, receipt, info = completed_fit(frozen, cell)
        members += native_members(folder, receipt)
        records.append(dict(**cell, mode=info["mode"], fit_dir=str(folder), best=descriptor(folder / "best.pt"),
            terminal=descriptor(folder / "terminal.pt"), scaler=descriptor(folder / "scaler.pkl"),
            rng=descriptor(folder / "post_training_rng.pt"), epochs=info["epochs"], best_epoch=info["best_epoch"]))
        other = folder.parent / "released"
        if folder.name == "stable":
            failed = read(other / "receipt.json"); outer = read(failed["job"]["path"])
            require(failed["status"] == "FAILED" and failed["error"].startswith("FloatingPointError(")
                    and outer["status"] == "FAILED" and outer["exit_code"] != 0, "Invalid numerical fallback")
            members += [descriptor(other / "receipt.json"), descriptor(failed["job"]["path"])]
            members += [descriptor(other / rel) for rel in failed["output_sha256"]]
    return write_metadata(Path(frozen["package"]) / "model_freeze.json", frozen, "models", job, records, members,
        dict(allow_normal_calibration=True, allow_test=False, primary_choice="best", formal_fits=6))


def scoring_model(frozen, cell, selected, rng_path):
    import torch
    from types import SimpleNamespace
    from experiments.redesign20261118 import official
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Formal inference needs exactly one assigned GPU")
    torch.set_num_threads(2)
    module = official.module_for(selected["mode"])
    model = module.CATCH(**frozen["configs"][cell["profile"]])
    model.model = module.CATCHModel(model.config).cuda()
    state = torch.load(verify_descriptor(selected["best"]), weights_only=True, map_location="cpu")
    require(tensor_state_finite(state), "Nonfinite selected checkpoint")
    model.early_stopping = SimpleNamespace(check_point=state)
    with verify_descriptor(selected["scaler"]).open("rb") as stream:
        model.scaler = pickle.load(stream)
    require(int(model.scaler.n_samples_seen_) == SPEC["fit"][1], "Wrong scaler support")
    restore_rng(torch.load(rng_path, weights_only=True, map_location="cpu"))
    return model


def native_scores(model, frame, expected_points):
    # For either trained profile use the released score formula/forward once.
    # detect_label is intentionally NOT invoked: its train+test pooled threshold
    # and preliminary overlapping inference passes would violate this protocol.
    scores, same = model.detect_score(frame)
    require(np.array_equal(scores, same) and scores.ndim == 1 and len(scores) == expected_points
            and np.isfinite(scores).all(), "Invalid native complete-window scores")
    return scores


def calibrate(frozen, cell, args):
    import torch
    package = Path(frozen["package"])
    models = metadata(package / "model_freeze.json", frozen, "models")
    selected = next(x for x in models["cells"] if x["id"] == cell["id"])
    def body(folder):
        model = scoring_model(frozen, cell, selected, verify_descriptor(selected["rng"]))
        torch.save(rng_state(), folder / "rng_before.pt")
        start, end = SPEC["calibration"]; used = support(start, end, model.config.seq_len)
        raw = np.load(Path(frozen["cache"]) / "features.npy", mmap_mode="r")
        frame = pd.DataFrame(raw[start:end], columns=frozen["data_manifest"]["columns"])
        scores = native_scores(model, frame, used["scored_points"])
        torch.save(rng_state(), folder / "rng_after.pt"); np.save(folder / "scores.npy", scores)
        result = dict(cell=cell, checkpoint=selected["best"], support=used,
            score_lambda=model.config.score_lambda, score="native TIME+score_lambda*FREQ; mean over all51 channels",
            draws=1, thresholds=thresholds(scores), scores=descriptor(folder / "scores.npy"),
            rng_before=descriptor(folder / "rng_before.pt"), rng_after=descriptor(folder / "rng_after.pt"),
            new_test_values_read=False)
        write(folder / "calibration.json", result)
        return result
    return stage(package / "calibration" / cell["id"], frozen, "calibrate", cell, args.job_name, "cuda",
        [descriptor(package / "model_freeze.json"), *models["members"]], body)


def freeze_tests(frozen, args):
    job = wrapper_guard(args.job_name, "cpu"); package = Path(frozen["package"])
    models = metadata(package / "model_freeze.json", frozen, "models"); members = [descriptor(package / "model_freeze.json")]
    records = []
    for cell in frozen["cells"]:
        folder = package / "calibration" / cell["id"]
        receipt = verify_receipt(folder / "receipt.json", frozen, "calibrate", cell)
        info = read(folder / "calibration.json"); scores = np.load(folder / "scores.npy", allow_pickle=False)
        selected = next(x for x in models["cells"] if x["id"] == cell["id"])
        require(info["cell"] == cell and info["checkpoint"] == selected["best"]
                and info["thresholds"] == thresholds(scores), "Normal calibration identity/quantiles changed")
        require(info["support"] == support(*SPEC["calibration"], frozen["configs"][cell["profile"]]["seq_len"]), "Calibration support changed")
        members += native_members(folder, receipt)
        records.append(dict(**cell, calibration=descriptor(folder / "calibration.json"),
            thresholds=info["thresholds"], test_rng=info["rng_after"], checkpoint=selected["best"]))
    return write_metadata(package / "test_freeze.json", frozen, "tests", job, records, members,
        dict(model_freeze=descriptor(package / "model_freeze.json"), allow_test=True, thresholds=12,
            independent_normal_calibration=True, new_test_values_read=False))


def metric_rows(labels, scores, operating_points, cell, common_points):
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support
    from experiments.redesign20261118 import official  # Registers the pinned CATCH package path.
    from ts_benchmark.evaluation.metrics.classification_metrics_label import affiliation_f
    del official
    y = np.asarray(labels, dtype=np.uint8); values = np.asarray(scores, dtype=np.float64)
    require(len(y) == len(values) and set(np.unique(y)) == {0, 1} and np.isfinite(values).all(), "Invalid test metric input")
    require(0 < common_points <= len(y), "Invalid common prefix")
    rows = []
    for support_name, n in (("native_full_windows", len(y)), ("common_prefix", common_points)):
        target, score = y[:n], values[:n]
        ap, auc = float(average_precision_score(target, score)), float(roc_auc_score(target, score))
        for operating in operating_points:
            pred = score > operating["threshold"]
            precision, recall, f1, _ = precision_recall_fscore_support(target, pred, average="binary", zero_division=0)
            affiliation = float(affiliation_f(target, pred)) if pred.any() else None
            if affiliation is not None and not math.isfinite(affiliation):
                affiliation = None
            rows.append(dict(**cell, support=support_name, points=n, positive_points=int(target.sum()),
                normal_points=int(np.sum(target == 0)), quantile=operating["quantile"], primary=operating["primary"],
                threshold=operating["threshold"], average_precision=ap, roc_auc=auc,
                precision=float(precision), recall=float(recall), f1=float(f1), affiliation_f1=affiliation,
                affiliation_unavailable_reason="native affiliation undefined/no predicted events" if affiliation is None else None,
                predicted_positive_points=int(pred.sum()), true_positive_points=int(np.sum(pred & (target == 1))),
                false_positive_points=int(np.sum(pred & (target == 0))),
                normal_labeled_test_fpr=float(np.mean(pred[target == 0])),
                calibration_fpr=operating["observed_fraction"], point_adjustment=False, padding=False))
    return rows



def label_run_rows(full_labels, scores, operating_points, cell, global_start):
    """Keep the population defined on all labels, including unscored tail runs."""
    y = np.asarray(full_labels, dtype=np.uint8)
    require(y.ndim == 1 and set(np.unique(y)) <= {0, 1} and len(scores) <= len(y), "Invalid full label population")
    transitions = np.diff(np.pad(y.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    rows = []
    for operating in operating_points:
        pred = threshold_decisions(scores, operating["threshold"])
        for ordinal, (start, end) in enumerate(zip(starts, ends), 1):
            left, right = int(start), min(int(end), len(scores))
            covered = max(0, right-left)
            positive = np.flatnonzero(pred[left:right]) if covered else np.empty(0, dtype=int)
            rows.append(dict(**cell, label_run_id=f"run-{ordinal:03d}", verified_attack_id=False,
                quantile=operating["quantile"], primary=operating["primary"],
                start_index=global_start+int(start), end_exclusive=global_start+int(end),
                duration_points=int(end-start), scored_points=covered, coverage=covered/int(end-start),
                detected=bool(len(positive)), first_positive_index=global_start+left+int(positive[0]) if len(positive) else None,
                unscored_tail_points=int(end-start)-covered, interpretation="offline threshold hit; not report timeliness"))
    return rows


def evaluate(frozen, cell, args):
    import torch
    package = Path(frozen["package"])
    tests = metadata(package / "test_freeze.json", frozen, "tests")
    require(tests["allow_test"] is True and tests["thresholds"] == 12, "Test gate incomplete")
    models = metadata(package / "model_freeze.json", frozen, "models")
    selected = next(x for x in models["cells"] if x["id"] == cell["id"])
    calibration = next(x for x in tests["cells"] if x["id"] == cell["id"])
    def body(folder):
        model = scoring_model(frozen, cell, selected, verify_descriptor(calibration["test_rng"]))
        torch.save(rng_state(), folder / "rng_before.pt")
        start, end = SPEC["test"]; used = support(start, end, model.config.seq_len)
        raw = np.load(Path(frozen["cache"]) / "features.npy", mmap_mode="r")
        frame = pd.DataFrame(raw[start:end], columns=frozen["data_manifest"]["columns"])
        scores = native_scores(model, frame, used["scored_points"])
        torch.save(rng_state(), folder / "rng_after.pt"); np.save(folder / "scores.npy", scores)
        full_labels = np.load(Path(frozen["cache"]) / "labels.npy", mmap_mode="r")[start:end]
        labels = full_labels[:len(scores)]
        require(int(full_labels.sum()) == 54621, "Pinned full test positive count changed")
        rows = metric_rows(labels, scores, calibration["thresholds"], cell, SPEC["test_common_prefix"])
        events = label_run_rows(full_labels, scores, calibration["thresholds"], cell, start)
        require(len(events) == 70, "Expected all35 label-runs at each of two normal operating points")
        write(folder / "label_runs.json", events)
        for operating in calibration["thresholds"]:
            np.save(folder / f"predictions_q{round(100*operating['quantile'])}.npy",
                    threshold_decisions(scores, operating["threshold"]).astype(np.uint8))
        result = dict(cell=cell, checkpoint=selected["best"], calibration=calibration["calibration"],
            support=used, rows=rows, scores=descriptor(folder / "scores.npy"),
            rng_before=descriptor(folder / "rng_before.pt"), rng_after=descriptor(folder / "rng_after.pt"),
            evaluation="unadjusted point AP/ROC/precision/recall/F1 and native affiliation; no padded tails",
            labels_are_point_annotations_not_verified_event_ids=True)
        write(folder / "metrics.json", result)
        return dict(cell=cell, support=used, rows=rows)
    return stage(package / "evaluation" / cell["id"], frozen, "evaluate", cell, args.job_name, "cuda",
        [descriptor(package / "test_freeze.json"), descriptor(package / "model_freeze.json"),
         *tests["members"], *models["members"]], body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "freeze-models", "calibrate", "freeze-tests", "evaluate"))
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--threads", type=int, choices=(2,), default=2)
    parser.add_argument("--id", choices=tuple(x["id"] for x in cells()))
    parser.add_argument("--mode", choices=("released", "stable"), default="released")
    parser.add_argument("--main-receipt", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/swat")
    args = parser.parse_args()
    if args.stage == "freeze":
        require(args.main_receipt is not None, "freeze requires --main-receipt")
        result = freeze(args)
    else:
        frozen = load_freeze(args.package_dir)
        if args.stage in ("fit", "calibrate", "evaluate"):
            require(args.id is not None, "Compute stage requires --id")
            result = {"fit": fit, "calibrate": calibrate, "evaluate": evaluate}[args.stage](frozen, cell_for(frozen, args.id), args)
        else:
            result = {"freeze-models": freeze_models, "freeze-tests": freeze_tests}[args.stage](frozen, args)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
