"""Staged optional partner experiment. No formal test exists before freeze-tests.

freeze -> 30 fit -> freeze-models -> 30 calibrate -> freeze-tests -> 30 evaluate
       -> summarize -> complete. Every compute command is a direct job.py child.
smoke is an explicitly separate CPU/normal-only fixture and cannot enter a gate.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from . import partner_data as d
from .partner_common import (ROOT, MODULE, require, read, write, sha, descriptor, verify_descriptor,
    source_freeze, source_hashes, final_main, load_freeze, cell_for, compute_stage,
    verify_receipt, verify_job, stage_freeze, utc)
from . import partner_models as m


def freeze(main_receipt, package):
    package = Path(package).resolve()
    require(not package.exists(), "Use a fresh optional partner package; never overwrite an attempt")
    commit, sources = source_freeze()
    main = final_main(main_receipt, full=True)
    value = dict(status="FROZEN", scope="optional_partner_30", fixture=False,
                 package=str(package), main_receipt=main, source_commit=commit,
                 source_sha256=sources, spec=d.SPEC, cells=d.cells(), created_utc=utc(), python=sys.executable)
    package.mkdir(parents=True, exist_ok=False); write(package / "freeze.json", value)
    plan = []
    for stage in ("fit", "calibrate", "evaluate"):
        for cell in value["cells"]:
            name = f"{cell['id']}-{stage}-v1"
            command = [sys.executable, "-B", "-m", MODULE, stage, "--freeze", str(package / "freeze.json"),
                       "--fit-id", cell["id"], "--device", "cuda", "--job-name", name]
            plan.append(dict(stage=stage, fit_id=cell["id"], job_name=name, command=command,
                             resource="one assigned GPU; two CPU threads", gpu_queue=cell["replicate"] % 2))
    name = "partner-summary-v1"
    plan.append(dict(stage="summarize", job_name=name, resource="CPU; two threads",
        command=[sys.executable, "-B", "-m", MODULE, "summarize", "--freeze", str(package / "freeze.json"),
                 "--device", "cpu", "--job-name", name]))
    write(package / "commands.json", dict(freeze_sha256=sha(package / "freeze.json"),
        metadata_stages=["freeze-models", "freeze-tests", "complete"], commands=plan,
        prerequisites="Finish and verify every native AND outer wrapper before the next metadata freeze"))
    return dict(freeze=descriptor(package / "freeze.json"), commands=descriptor(package / "commands.json"), fits=30)


def stage_path(frozen, stage, cell):
    return Path(frozen["package"]) / stage / cell["id"]


def metadata(frozen, name, expected_stage):
    path = Path(frozen["package"]) / name
    value = read(path)
    require(value.get("status") == "FROZEN" and value.get("scope") == "optional_partner_30"
            and value.get("stage") == expected_stage, "Missing or foreign prerequisite stage")
    require(value["freeze_sha256"] == sha(Path(frozen["package"]) / "freeze.json")
            and value["source_sha256"] == frozen["source_sha256"], "Prerequisite freeze source mismatch")
    require({row["id"] for row in value["cells"]} == {row["id"] for row in frozen["cells"]}
            and len(value["cells"]) == 30, "Prerequisite stage does not contain the full 30-cell matrix")
    for row in value["members"]:
        verify_descriptor(row)
    return value


def fit(frozen, cell, device, job_name):
    out = stage_path(frozen, "fits", cell)
    return compute_stage(out, frozen, "fit", cell, job_name, device,
                         [descriptor(Path(frozen["package"]) / "freeze.json")],
                         lambda folder: m.train_cell(folder, cell, device))


def freeze_models(frozen):
    members = []; records = []; paired = {}; paired_data = {}
    for cell in frozen["cells"]:
        folder = stage_path(frozen, "fits", cell); path = folder / "receipt.json"
        native = verify_receipt(path, frozen, "fit", cell); info = read(folder / "fit.json")
        require(info["cell"] == cell and not info["fixture"] and info["updates"] == d.SPEC["updates"]
                and info["batch_size"] == d.SPEC["batch_size"] and info["validation_draws"] == d.SPEC["draws"],
                "Wrong formal normal training budget or cell")
        history = read(folder / "history.json")
        require([row["update"] for row in history] == list(range(64, 1281, 64)), "Incomplete normal validation trajectory")
        best = min(history, key=lambda row: (row["validation_mse"], row["update"]))
        require(best["update"] == info["best_update"] and best["validation_mse"] == info["best_validation_mse"],
                "Best checkpoint was not selected by the fixed normal rule")
        for choice in d.SPEC["choices"]:
            require(sha(folder / f"{choice}.pt") == info["checkpoint_sha256"][choice], "Checkpoint hash mismatch")
        key = (cell["replicate"], cell["condition"])
        paired_data.setdefault(key, []).append((d.canonical(info["normal_input_array_sha256"]), info["scaler_sha256"]))
        pair = paired.setdefault(cell["replicate"], [])
        pair.append((info["initial_state_sha256"], info["order_prefix_sha256"]))
        members.extend([descriptor(path), verify_job(native["job"]), descriptor(folder / "fit.json"),
                        descriptor(folder / "scaler.json"), descriptor(folder / "history.json")])
        checkpoints = {choice: descriptor(folder / f"{choice}.pt") for choice in d.SPEC["choices"]}
        members.extend(checkpoints.values())
        records.append(dict(**cell, checkpoints=checkpoints, best_update=info["best_update"],
                            initial_state_sha256=info["initial_state_sha256"]))
    require(all(len(set(rows)) == 1 for rows in paired.values()), "Initialization/order pairing broke across conditions/arms")
    require(all(len(rows) == 2 and len(set(rows)) == 1 for rows in paired_data.values()), "Normal data/scaler pairing broke across arms")
    return stage_freeze(Path(frozen["package"]) / "model_freeze.json", frozen, "models", members,
                        dict(cells=records, fits=30, updates_per_fit=1280, test_generated=False))


def calibrate(frozen, cell, device, job_name):
    models = metadata(frozen, "model_freeze.json", "models")
    selected = next(row for row in models["cells"] if row["id"] == cell["id"])
    fit_dir = stage_path(frozen, "fits", cell); scaler_path = fit_dir / "scaler.json"
    fit_receipt = verify_receipt(fit_dir / "receipt.json", frozen, "fit", cell)
    inputs = [descriptor(Path(frozen["package"]) / "model_freeze.json"), descriptor(fit_dir / "receipt.json"),
              descriptor(scaler_path), *selected["checkpoints"].values(), verify_job(fit_receipt["job"])]
    def body(folder):
        m.configure(device); scaler = read(scaler_path)
        raw = d.split(cell, "calibration"); validation = d.split(cell, "validation")
        candidates = {}; scores_to_save = {}; profiles = {}
        for choice in d.SPEC["choices"]:
            checkpoint = verify_descriptor(selected["checkpoints"][choice])
            scores, diagnostics = m.model_scores(checkpoint, raw, scaler, cell, "calibration", range(len(raw)), device)
            thresholds = {form: float(np.quantile(values, .95, method="linear")) for form, values in scores.items()}
            scores_to_save.update({f"{choice}_{form}": values for form, values in scores.items()})
            candidates[choice] = dict(checkpoint=selected["checkpoints"][choice], thresholds=thresholds, diagnostics=diagnostics)
            profiles[choice] = m.normal_mask_profile(checkpoint, validation, scaler, cell, device)
        baselines = {}
        if cell["arm"] == "frequency":
            normal_fit = d.split(cell, "fit"); fitted = m.fit_baselines(normal_fit, scaler, cell["condition"])
            np.savez_compressed(folder / "baselines.npz", **fitted)
            for method, values in m.baseline_scores(raw, scaler, cell["condition"], fitted).items():
                baselines[method] = dict(available=values is not None,
                    threshold=float(np.quantile(values, .95, method="linear")) if values is not None else None,
                    unavailable_reason="No privileged partner exists in the none condition" if values is None else None)
                if values is not None:
                    scores_to_save[f"baseline_{method}"] = values
        np.savez_compressed(folder / "normal_scores.npz", **scores_to_save)
        value = dict(cell=cell, calibration_array_sha256=d.array_sha(raw), validation_array_sha256=d.array_sha(validation),
                     normal_records=len(raw), quantile=.95, quantile_method="linear", strict_greater=True,
                     candidates=candidates, baselines=baselines, normal_only=True)
        write(folder / "calibration.json", value); write(folder / "normal_mask_profiles.json", profiles)
        return dict(candidates=2, neural_thresholds=6, baseline_models=len(baselines), normal_only=True)
    return compute_stage(stage_path(frozen, "calibration", cell), frozen, "calibrate", cell,
                         job_name, device, inputs, body)


def freeze_tests(frozen):
    models = metadata(frozen, "model_freeze.json", "models")
    members = [descriptor(Path(frozen["package"]) / "model_freeze.json")]; records = []
    for cell in frozen["cells"]:
        folder = stage_path(frozen, "calibration", cell)
        native = verify_receipt(folder / "receipt.json", frozen, "calibrate", cell)
        value = read(folder / "calibration.json")
        require(value["cell"] == cell and value["normal_only"] and value["normal_records"] == 2048
                and value["quantile"] == .95 and value["strict_greater"], "Wrong normal calibration contract")
        selected = next(row for row in models["cells"] if row["id"] == cell["id"])
        require(set(value["candidates"]) == set(d.SPEC["choices"]), "Missing checkpoint choice")
        for choice, candidate in value["candidates"].items():
            require(candidate["checkpoint"] == selected["checkpoints"][choice]
                    and set(candidate["thresholds"]) == {"TIME", "FREQ", "JOINT"}
                    and all(np.isfinite(x) and x >= 0 for x in candidate["thresholds"].values()),
                    "Calibration checkpoint or score form changed")
        require(set(value["baselines"]) == (set(d.SPEC["baseline_names"]) if cell["arm"] == "frequency" else set()),
                "Missing or duplicated baseline identity")
        for method, row in value["baselines"].items():
            expected = not (method == "known_relation" and cell["condition"] == "none")
            require(row["available"] == expected and (row["threshold"] is None if not expected else np.isfinite(row["threshold"])),
                    "Wrong known-relation availability or baseline threshold")
        members.extend([descriptor(folder / "receipt.json"), verify_job(native["job"]), descriptor(folder / "calibration.json"),
                        descriptor(folder / "normal_scores.npz"), descriptor(folder / "normal_mask_profiles.json")])
        if value["baselines"]:
            members.append(descriptor(folder / "baselines.npz"))
        records.append(dict(**cell, calibration=descriptor(folder / "calibration.json")))
    return stage_freeze(Path(frozen["package"]) / "test_freeze.json", frozen, "tests", members,
                        dict(cells=records, candidates=60, neural_thresholds=180, baseline_cells=15,
                             test_generated=False, selection_after_test_forbidden=True))


def evaluate(frozen, cell, device, job_name):
    tests = metadata(frozen, "test_freeze.json", "tests")
    calibration_dir = stage_path(frozen, "calibration", cell); fit_dir = stage_path(frozen, "fits", cell)
    cal_native = verify_receipt(calibration_dir / "receipt.json", frozen, "calibrate", cell)
    cal = read(calibration_dir / "calibration.json"); scaler = read(fit_dir / "scaler.json")
    selected = next(row for row in tests["cells"] if row["id"] == cell["id"])
    require(descriptor(calibration_dir / "calibration.json") == selected["calibration"], "Changed frozen calibration")
    inputs = [descriptor(Path(frozen["package"]) / "test_freeze.json"), descriptor(calibration_dir / "receipt.json"),
              selected["calibration"], descriptor(fit_dir / "scaler.json"), verify_job(cal_native["job"]),
              *[row["checkpoint"] for row in cal["candidates"].values()]]
    if cal["baselines"]:
        inputs.append(descriptor(calibration_dir / "baselines.npz"))
    def body(folder):
        m.configure(device)
        clean = d.split(cell, "test"); order = d.positive_order(cell); positive = order[:len(clean)//2]
        transformed = {family: d.alter(clean if family in d.BENIGN else clean[positive], family, cell["condition"])
                       for family in d.FAMILIES}
        construction = d.construction_audit(clean, cell["condition"])
        require(all(row["finite"] and (not row["preserves_whole_record_spectral_magnitude"] or row["magnitude_max_error"] < 1e-5)
                    for row in construction), "Power-preserving construction audit failed; do not change tolerance")
        write(folder / "construction.json", dict(clean_array_sha256=d.array_sha(clean), transforms=construction,
            evaluated_array_sha256={family: d.array_sha(x) for family, x in transformed.items()},
            positive_order_sha256=d.array_sha(order), phase_includes_measurement_noise=True,
            none_condition_transform_is_normal_in_law=True, whole_record_only=True))
        metrics = []; benign = []; raw_scores = {}; scores_by_model = []
        for choice in d.SPEC["choices"]:
            checkpoint = verify_descriptor(cal["candidates"][choice]["checkpoint"])
            clean_scores, _ = m.model_scores(checkpoint, clean, scaler, cell, "test", range(len(clean)), device)
            values = {"clean": clean_scores}
            for family, x in transformed.items():
                indices = range(len(clean)) if family in d.BENIGN else positive
                values[family], _ = m.model_scores(checkpoint, x, scaler, cell, "test", indices, device)
            scores_by_model.append((choice, "CATCH", values, cal["candidates"][choice]["thresholds"]))
        if cal["baselines"]:
            with np.load(calibration_dir / "baselines.npz", allow_pickle=False) as saved:
                fitted = {key: saved[key] for key in saved.files}
            all_scores = {"clean": m.baseline_scores(clean, scaler, cell["condition"], fitted)}
            all_scores.update({family: m.baseline_scores(x, scaler, cell["condition"], fitted) for family, x in transformed.items()})
            for method, row in cal["baselines"].items():
                values = {family: {"diagnostic": scores[method]} for family, scores in all_scores.items()}
                scores_by_model.append(("normal_fit", method, values, {"diagnostic": row["threshold"]}))
        for choice, method, values, thresholds in scores_by_model:
            for form, threshold in thresholds.items():
                prefix = f"{choice}_{method}_{form}"
                available = values["clean"][form] is not None
                key = dict(**cell, choice=choice, method=method, score_form=form, available=available,
                           primary_model_result=method == "CATCH" and choice == "best" and form == "TIME")
                for family, scores in values.items():
                    if available:
                        raw_scores[f"{prefix}_{family}"] = scores[form]
                for family in d.FAMILIES:
                    if family in d.BENIGN:
                        clean_scores = values["clean"][form]; transformed_scores = values[family][form]
                        benign.append(dict(**key, family=family, records=len(clean), threshold=threshold,
                            clean_fpr=float(np.mean(clean_scores > threshold)) if available else None,
                            benign_fpr=float(np.mean(transformed_scores > threshold)) if available else None,
                            newly_alarming_fraction=float(np.mean((transformed_scores > threshold) & ~(clean_scores > threshold))) if available else None,
                            unavailable_reason=None if available else "No true partner in none"))
                    else:
                        for prevalence in d.SPEC["prevalences"]:
                            result = m.detection_metrics(values["clean"][form], values[family][form], positive, prevalence, threshold) if available else dict(
                                prevalence_requested=prevalence, prevalence_actual=int(prevalence*len(clean))/len(clean), records=len(clean),
                                positive_records=int(prevalence*len(clean)), ap=None, detected=None, recall=None, false_positive_records=None,
                                fpr=None, clean_fpr=None, threshold=None, positive_index_sha256=d.array_sha(positive[:int(prevalence*len(clean))]))
                            metrics.append(dict(**key, family=family, primary_family=family in d.PRIMARY,
                                primary_prevalence=prevalence == .05, **result,
                                unavailable_reason=None if available else "No true partner in none"))
        np.savez_compressed(folder / "raw_scores.npz", positive_indices=positive, **raw_scores)
        pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
        pd.DataFrame(benign).to_csv(folder / "benign.csv", index=False)
        return dict(neural_candidates=2, baseline_methods=len(cal["baselines"]), metric_rows=len(metrics),
                    benign_rows=len(benign), test_array_sha256=d.array_sha(clean), no_fits=True)
    return compute_stage(stage_path(frozen, "evaluation", cell), frozen, "evaluate", cell,
                         job_name, device, inputs, body)


def summarize(frozen, job_name):
    from .partner_summary import build_summary
    metadata(frozen, "test_freeze.json", "tests")
    inputs = []
    for cell in frozen["cells"]:
        for stage, native_stage in (("fits", "fit"), ("calibration", "calibrate"), ("evaluation", "evaluate")):
            path = stage_path(frozen, stage, cell) / "receipt.json"
            native = verify_receipt(path, frozen, native_stage, cell)
            inputs.extend([descriptor(path), verify_job(native["job"])])
            inputs.extend(descriptor(path.parent / name) for name in native["output_sha256"])
    return compute_stage(Path(frozen["package"]) / "summary", frozen, "summarize", None,
                         job_name, "cpu", inputs, lambda folder: build_summary(frozen, folder))


def complete(frozen):
    final_main(frozen["main_receipt"]["path"], full=True)
    metadata(frozen, "model_freeze.json", "models"); metadata(frozen, "test_freeze.json", "tests")
    artifacts = {}; package = Path(frozen["package"])
    def add(row):
        path = verify_descriptor(row); artifacts[str(path)] = row["sha256"]
    for name in ("freeze.json", "commands.json", "model_freeze.json", "test_freeze.json"):
        add(descriptor(package / name))
    for cell in frozen["cells"]:
        for stage, native_stage in (("fits", "fit"), ("calibration", "calibrate"), ("evaluation", "evaluate")):
            path = stage_path(frozen, stage, cell) / "receipt.json"
            native = verify_receipt(path, frozen, native_stage, cell)
            add(descriptor(path)); add(verify_job(native["job"]))
            for name in native["output_sha256"]:
                add(descriptor(path.parent / name))
    path = package / "summary/receipt.json"; native = verify_receipt(path, frozen, "summarize")
    add(descriptor(path)); add(verify_job(native["job"]))
    for name in native["output_sha256"]:
        add(descriptor(path.parent / name))
    value = dict(status="COMPLETED", scope="complete_optional_partner_package", final_optional_package=True,
                 main_receipt=frozen["main_receipt"], source_commit=frozen["source_commit"], source_sha256=frozen["source_sha256"],
                 formal_neural_fits=30, updates_per_fit=1280, total_optimizer_updates=38400, independent_replicates=5,
                 candidates=60, conditions=d.CONDITIONS, arms=d.ARMS,
                 artifacts=[dict(path=path, sha256=digest) for path, digest in sorted(artifacts.items())],
                 statistics="five raw paired replicates; descriptive mean/sample SD; no significance or universal-superiority claim")
    target = package / "package_receipt.json"
    if target.exists():
        require(read(target) == json.loads(json.dumps(value)), "Final optional receipt already differs")
    else:
        write(target, value)
    return descriptor(target)


def smoke(out):
    """One excluded data/model seed; six short normal-only integration cells."""
    out = Path(out); require(not out.exists(), "Smoke output already exists; preserve it")
    out.mkdir(parents=True)
    rows = []
    for condition in d.CONDITIONS:
        for arm in d.ARMS:
            cell = dict(id=f"fixture-{condition}-{arm}", replicate=999, data_seed=999, model_seed=999,
                        condition=condition, arm=arm)
            folder = out / cell["id"]; folder.mkdir()
            rows.append(m.train_cell(folder, cell, "cpu", smoke=True))
    require(len({row["initial_state_sha256"] for row in rows}) == 1
            and len({row["order_prefix_sha256"] for row in rows}) == 1, "Smoke initialization/order pairing failed")
    value = dict(status="COMPLETED", fixture=True, scope="normal_only_software_smoke_not_formal_fit",
                 data_seed=999, model_seed=999, cells=6, updates_per_cell=4, test_generated=False,
                 calibration_generated=False, source_sha256=source_hashes(), fits=rows)
    write(out / "smoke_receipt.json", value)
    return descriptor(out / "smoke_receipt.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "fit", "freeze-models", "calibrate", "freeze-tests", "evaluate", "summarize", "complete", "smoke"))
    p.add_argument("--main-receipt"); p.add_argument("--out"); p.add_argument("--freeze")
    p.add_argument("--fit-id"); p.add_argument("--job-name"); p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.stage == "smoke":
        require(args.out and not args.freeze, "Smoke requires its own fresh --out and no formal freeze")
        result = smoke(args.out)
    elif args.stage == "freeze":
        require(args.out and args.main_receipt, "freeze requires --out and --main-receipt")
        result = freeze(args.main_receipt, args.out)
    else:
        require(args.freeze, "This stage requires --freeze")
        frozen = load_freeze(args.freeze)
        if args.stage in ("fit", "calibrate", "evaluate"):
            cell = cell_for(frozen, args.fit_id)
            result = globals()[args.stage](frozen, cell, args.device, args.job_name)
        elif args.stage == "freeze-models": result = freeze_models(frozen)
        elif args.stage == "freeze-tests": result = freeze_tests(frozen)
        elif args.stage == "summarize": result = summarize(frozen, args.job_name)
        else: result = complete(frozen)
    print(json.dumps(result if args.stage in ("freeze", "smoke", "complete") else dict(stage=args.stage, status=result["status"])), flush=True)


if __name__ == "__main__":
    main()
