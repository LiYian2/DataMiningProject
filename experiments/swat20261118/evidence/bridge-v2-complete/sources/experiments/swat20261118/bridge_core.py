"""Freeze and train the nine SWaT label bridge identities; never submit jobs.

The separate bridge.py evaluator is not a training dependency. New test forwards
must await its complete 9-new + 3-reused checkpoint barrier.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SEEDS = (2021, 3021, 4021)
ATTENTION = ("released", "strict")
UPDATE = ("released", "current")
RAW_SHA = "a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x") as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def artifact(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def verify_artifact(item):
    require(artifact(item["path"]) == item, f"bound artifact changed: {item['path']}")


def identities():
    return [dict(id=f"label-{attention}-{update}-{seed}", profile="label",
                 attention=attention, update=update, seed=seed,
                 reused=(attention == update == "released"))
            for attention in ATTENTION for update in UPDATE for seed in SEEDS]


def validate_identities(rows):
    require(rows == identities(), "bridge identities must be the fixed four cells x three original seeds")


def official():
    from experiments.redesign20261118 import official as module
    return module


def sources():
    value = official().sources()
    paths = [HERE / name for name in ("bridge_core.py", "bridge_runtime.py", "bridge_PROTOCOL.md")]
    paths += [ROOT / "experiments/redesign20261118" / name for name in
              ("official_control.py", "historical_official.py", "job.py")]
    paths += [ROOT / "CATCH/ts_benchmark" / name for name in
              ("baselines/utils.py", "utils/random_utils.py", "utils/data_processing.py")]
    paths += sorted((ROOT / "CATCH/ts_benchmark/evaluation/metrics").rglob("*.py"))
    paths += [ROOT / "CATCH/scripts/multivariate_detection/detect_label/SWAT_script/CATCH.sh"]
    for path in paths:
        value[str(path.relative_to(ROOT))] = sha(path)
    return value


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "numpy", "pandas", "scikit-learn", "scipy", "einops", "matplotlib")}


def design():
    return dict(profile="label", seq_len=192, channels=51, batch_size=64,
                epochs_max=5, patience=3, normal_rows=495000, fit_rows=396000,
                validation_rows=99000, train_windows=395809, batches_per_epoch=6185,
                full_backbone_updates=30925, K=100,
                current_full_mask_updates=310, released_full_mask_steps=305,
                current_cycle="global backbone-update count; crosses validation/epoch boundaries",
                current_batch="reuse first normal batch of each K-cycle for the mask-only step",
                current_loss="native MSE + 0.005 DCL + 0.005 complex-magnitude frequency loss",
                current_partial_cycle="only final training stop truncates a K-cycle",
                strict_surrogate="softmax(scores/sqrt(head_dim))*M_ST, then row renormalization",
                strict_underflow="fail explicitly; no epsilon, detached boolean exclusion or gradient clipping",
                sampler="original independent-per-patch two-logit sampler; stable [a,-a] restart only after an observed nonfinite mask",
                diagonal="native fixed self-edge 1, zero generator-logit derivative",
                dcl="unchanged native cosine, off-diagonal L1 density, native denominator",
                learning_rates="native OneCycle initialization then native type1 epoch adjustment for BOTH optimizers",
                validation="unchanged shuffled normal validation loader, stochastic masks, native MSE early stopping",
                best_tie="native EarlyStopping accepts an equal validation score and saves the later checkpoint",
                inference="unchanged native detect_label three-pass stochastic scoring",
                threshold="native np.percentile(concat(overlap_train_scores,overlap_test_scores),97); strict >",
                independent_normal_calibration=False, anomaly_ratio_percent=3.0,
                test_rows=449919, test_positive_points=54621, positive_label_runs=35,
                covered_test_points=449856, zero_padded_tail_points=63,
                target_metrics=["affiliation_f1", "f1"],
                all_new_fits_before_any_new_attack_forward=True,
                reference_historical_2021="original admitted metrics; A40 replay retained as discrepancy, never substituted",
                reuse_baseline_test_inference=False,
                purpose="attention/update implementation sensitivity under the label profile; no synchronous-study equivalence claim",
                shared_seed_is_not_matched_rng_stream=True,
                no_main_model_selection=True, threads=2)


def reuse_rows(registry, suite):
    require(suite.get("status") == "COMPLETED" and suite.get("scope") == "six_official_published_metrics",
            "official suite must already be completed")
    result = []
    for identity in identities():
        if not identity["reused"]:
            continue
        frozen = [x for x in registry["fits"] if x["profile"] == "label" and x["seed"] == identity["seed"]]
        metrics = [x for x in suite["fits"] if x["profile"] == "label" and x["seed"] == identity["seed"]]
        require(len(frozen) == len(metrics) == 1, "a released baseline is missing or duplicated")
        frozen, metrics = frozen[0], metrics[0]
        require(frozen["mode"] == metrics["mode"] == "released", "baseline sampler/implementation was relabeled")
        require(frozen["checkpoint_sha256"] == metrics["checkpoint_sha256"], "official suite checkpoint differs")
        evidence = []
        for path_key, hash_key in (("metrics_path", "metrics_sha256"),
                                   ("evaluation_receipt_path", "evaluation_receipt_sha256")):
            item = artifact(metrics[path_key])
            require(item["sha256"] == metrics[hash_key], "official metric/replay receipt changed")
            evidence.append(item)
        if identity["seed"] == 2021:
            require(metrics["archive_status"] == "ADMITTED" and metrics["original_historical_metrics_used"] is True,
                    "historical2021 must retain its admitted ORIGINAL result")
            require(metrics["replay_status"] in ("VERIFIED", "DISCREPANCY"), "historical replay incomplete")
        result.append(dict(**identity, frozen=frozen, official=metrics, evidence=evidence))
    return result


def freeze_plan(args):
    from experiments.redesign20261118 import historical_official as historical
    from experiments.redesign20261118 import official_control
    out = args.out.resolve()
    require(not out.exists(), "new bridge package must preserve prior outputs")
    owned = [str(HERE / name) for name in ("bridge_core.py", "bridge_runtime.py", "bridge_PROTOCOL.md")]
    require(not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--", *owned], text=True).strip(),
            "commit the bridge training sources/protocol before freezing a real-data plan")
    registry = historical.validate_registry(args.official_freeze)
    suite = read(args.official_suite)
    require(any(x["path"] == str(args.official_freeze.resolve()) and x["sha256"] == sha(args.official_freeze)
                for x in suite["artifacts"]), "suite does not bind the supplied official freeze")
    for item in suite["artifacts"]:
        require(sha(item["path"]) == item["sha256"], "completed suite artifact changed")
    reused = reuse_rows(registry, suite)
    cache, manifest = official_control.cache_identity()
    require(manifest["sha256"] == RAW_SHA and manifest["shape"] == [944919, 51], "wrong native SWaT data")
    config, _ = historical.resolved_config("label")
    plan = dict(schema_version=1, kind="swat_label_implementation_bridge", status="FROZEN",
                created_utc=now(), out=str(out), identities=identities(), design=design(),
                config=config, sources=sources(), environment=versions(), cache=cache, dataset=manifest,
                official_freeze=artifact(args.official_freeze), official_suite=artifact(args.official_suite),
                reused=reused, attack_forward_allowed=False,
                parent_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip())
    out.mkdir(parents=True)
    write(out / "plan.json", plan)
    commands = []
    for row in plan["identities"]:
        if not row["reused"]:
            commands.append(dict(id=row["id"], threads=2, gpu="operator assigns one visible device",
                command=[sys.executable, "-m", "experiments.swat20261118.bridge_core", "fit",
                         "--plan", str(out / "plan.json"), "--id", row["id"], "--threads", "2"]))
    write(out / "fit_commands.json", dict(plan=artifact(out / "plan.json"), tasks=commands,
                                            automatic_submission=False, new_fits=9, reused_fits=3))
    print(json.dumps(dict(status="FROZEN", plan=artifact(out / "plan.json"), fits=9, reused=3)), flush=True)


def validate_plan(path, data=False):
    plan = read(path)
    require(plan.get("kind") == "swat_label_implementation_bridge" and plan.get("status") == "FROZEN",
            "not an immutable bridge plan")
    validate_identities(plan["identities"])
    require(plan["design"] == design() and plan["sources"] == sources(), "bridge training contract changed after freeze")
    require(plan["attack_forward_allowed"] is False, "training plan cannot authorize test forwards")
    require(plan["environment"] == versions(), "training/inference package versions changed after plan freeze")
    verify_artifact(plan["official_freeze"])
    verify_artifact(plan["official_suite"])
    if data:
        from experiments.redesign20261118 import official_control
        cache, manifest = official_control.cache_identity()
        require(cache == plan["cache"] and manifest == plan["dataset"], "raw/cache data changed since bridge freeze")
    return plan


def job_parent(identity):
    require(all(os.environ.get(key) == "2" for key in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")),
            "bridge compute requires the frozen two-thread environment")
    command = Path(f"/proc/{os.getppid()}/cmdline").read_bytes().split(b"\0")
    command = [x.decode() for x in command if x]
    script_form = any(Path(x).name == "job.py" for x in command)
    module_form = any(command[i:i+2] == ["-m", "experiments.redesign20261118.job"]
                      for i in range(len(command)-1))
    require(script_form or module_form, "fit/evaluate must be a direct child of the frozen job.py wrapper")
    name = command[command.index("--name") + 1]
    require(identity in command and command[command.index("--threads") + 1] == "2", "job command identity/threads differ")
    receipt_path = ROOT / "results/redesign20261118/jobs" / name / "receipt.json"
    receipt = read(receipt_path)
    own_command = [x.decode() for x in Path("/proc/self/cmdline").read_bytes().split(b"\0") if x]
    require(receipt["status"] == "RUNNING" and receipt["pid"] == os.getppid()
            and receipt["name"] == name and receipt["threads"] == 2
            and receipt["gpu"] in ("0", "1", "slurm")
            and receipt["cuda_visible_devices"] == os.environ.get("CUDA_VISIBLE_DEVICES")
            and receipt["command"] == own_command,
            "direct wrapper receipt PID/GPU/threads/argv does not match this process")
    return dict(pid=os.getppid(), name=name, receipt_path=str(receipt_path))


def fit(args):
    import torch
    from experiments.swat20261118.bridge_runtime import TrainingAudit, patched_native, MaskSamplerNonfinite
    require(args.threads == 2, "bridge fits require exactly two compute threads")
    plan = validate_plan(args.plan, data=True)
    from ts_benchmark.utils.random_utils import fix_random_seed
    selected = [row for row in plan["identities"] if row["id"] == args.id and not row["reused"]]
    require(len(selected) == 1, "identity is not one of the nine new fits")
    row, parent = selected[0], job_parent(args.id)
    out = Path(plan["out"]) / "fits" / args.id
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one authorized visible GPU is required")
    base = dict(**row, plan=artifact(args.plan), parent_job=parent, started_utc=now(),
                environment=versions(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                gpu=torch.cuda.get_device_name(0), python=sys.version, sources=plan["sources"],
                independent_normal_calibration=False, new_test_forward=False)
    attempts = []
    write(out / "status.json", dict(status="RUNNING", **base))
    publisher = official()
    module = importlib.import_module("ts_benchmark.baselines.catch.CATCH")
    train, manifest = publisher.normal_frame()
    require(manifest == plan["dataset"], "normal loader manifest changed")
    try:
        for sampler in ("released", "stable"):
            attempt = out / sampler
            attempt.mkdir()
            tick = time.perf_counter()
            native_stopping = module.EarlyStopping
            audit = TrainingAudit(row["update"], attempt)
            write(attempt / "status.json", dict(status="RUNNING", sampler=sampler, **base))
            class RecordedStopping(native_stopping):
                def __call__(self, val_loss, model):
                    if not bool(torch.isfinite(torch.as_tensor(val_loss))):
                        raise FloatingPointError("nonfinite normal validation")
                    super().__call__(val_loss, model)
                    with (attempt / "validation.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(loss=float(val_loss), best=float(self.val_loss_min))) + "\n")
                def save_checkpoint(self, val_loss, model):
                    super().save_checkpoint(val_loss, model)
                    torch.save(self.check_point, attempt / "checkpoint.pt")
            try:
                fix_random_seed(row["seed"])
                module.EarlyStopping = RecordedStopping
                with patched_native(module, row["attention"], row["update"], sampler, audit) as compiled:
                    (attempt / "detect_fit.executed.py").write_text(compiled)
                    model = module.CATCH(**plan["config"])
                    torch.cuda.reset_peak_memory_stats()
                    model.detect_fit(train, None)
                    require(vars(model.config) == plan["config"], "effective official label configuration changed")
                    with (attempt / "scaler.pkl").open("wb") as stream:
                        pickle.dump(model.scaler, stream)
                    torch.save(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()), attempt / "inference_rng.pt")
                    torch.save(model.model.state_dict(), attempt / "terminal.pt")
                    summary = audit.summary()
                    require(summary["period"] == 100 and summary["model_updates"] == 6185 * len(summary["epochs"]),
                            "unexpected native training support/update count")
                    expected_mask = ((summary["model_updates"] + 99) // 100 if row["update"] == "current"
                                     else 61 * len(summary["epochs"]))
                    require(summary["mask_updates"] == expected_mask, "mask update trace does not match frozen cycle")
                    receipt = dict(status="COMPLETED", sampler=sampler, **base, ended_utc=now(),
                        config=vars(model.config), dataset=manifest, audit=summary,
                        seconds=time.perf_counter()-tick, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        artifacts=[artifact(attempt / name) for name in
                            ("checkpoint.pt", "terminal.pt", "scaler.pkl", "inference_rng.pt", "validation.jsonl", "history.jsonl", "detect_fit.executed.py")])
                    write(attempt / "fit.json", receipt)
                    write(attempt / "status.json", receipt, exclusive=False)
                attempts.append(dict(sampler=sampler, status="COMPLETED", receipt=artifact(attempt / "fit.json")))
                write(out / "fit.json", dict(status="COMPLETED", **base, selected_attempt=str(attempt), attempts=attempts))
                write(out / "status.json", dict(status="COMPLETED", **base, selected_attempt=str(attempt), attempts=attempts), exclusive=False)
                print(json.dumps(dict(status="COMPLETED", id=args.id, sampler=sampler,
                                      seconds=receipt["seconds"], model_updates=summary["model_updates"], mask_updates=summary["mask_updates"])), flush=True)
                return
            except BaseException as exc:
                failure = dict(status="FAILED", sampler=sampler, **base, seconds=time.perf_counter()-tick,
                               traceback=traceback.format_exc(), exception_type=type(exc).__name__)
                write(attempt / "status.json", failure, exclusive=False)
                attempts.append(dict(sampler=sampler, status="FAILED", receipt=artifact(attempt / "status.json")))
                if sampler != "released" or not isinstance(exc, MaskSamplerNonfinite):
                    raise
                # Restart from the original seed only after the diagnosed sampler failure.
                # Release the failed model/optimizer graph; never modify an existing attempt.
                if "model" in locals():
                    del model
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            finally:
                module.EarlyStopping = native_stopping
        raise AssertionError("stable sampler attempt did not return or fail")
    except BaseException:
        write(out / "status.json", dict(status="FAILED", **base, attempts=attempts,
                                       traceback=traceback.format_exc()), exclusive=False)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("freeze-plan")
    plan.add_argument("--official-freeze", type=Path, required=True)
    plan.add_argument("--official-suite", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    trainer = sub.add_parser("fit")
    trainer.add_argument("--plan", type=Path, required=True)
    trainer.add_argument("--id", required=True, choices=[r["id"] for r in identities() if not r["reused"]])
    trainer.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    {"freeze-plan": freeze_plan, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
