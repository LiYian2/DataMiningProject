"""Durable inference/evaluation stages; no fitting or label loading in this module.

After committing the source, run these stages in order with the same --block:
  freeze-checkpoints; normal-submit; baselines-submit; calibration-submit;
  freeze-attacks; attack-submit; evaluation-submit; complete
Submission stages return SUBMITTED/PENDING until outputs pass their own receipts
and hashes. Re-run a stage safely; --dry-run prints commands without submitting.
Default block=all requires30 formal fits. Explicit main18/access12 blocks are
permitted by redesign14.2 step4 and PROTOCOL step6; every package still freezes
the full30-fit analysis registry before any attack inference. Best and terminal
catalogs are separate. Exactly identical selected checkpoints share predictions.

Outputs: results/redesign20261118/inference/<block>/package_receipt.json.
This is an INDUSTRIAL intermediate receipt, never the final main-package receipt:
root must additionally verify SWaT6, historical synthetic, figures and tables.
No stage deletes/restarts incomplete output. Preserve failed artifacts and resolve
an interrupted submission via reconcile --task NAME --tsp-id ID, after inspecting
its queue. Source/fit/selection changes require a fresh package and a new freeze.
"""
from __future__ import annotations
import argparse
import datetime
import fcntl
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/redesign20261118"
SEEDS = (2021, 3021, 4021)
CHOICES = ("best", "terminal")
NORMAL = (("train1", "calibration"), ("train2", "calibration"),
          ("train3", "evaluation"), ("train4", "evaluation"))
ATTACK = (("test1", "evaluation"), ("test2", "evaluation"))
SOURCE_NAMES = ("inference_control.py", "job.py", "campaign.py", "train.py", "data.py",
                "model.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py", "PROTOCOL.md")
TABLES = ("point_metrics", "offline_events", "offline_localization", "report_metrics", "report_events",
          "report_localization", "paired_contrasts", "contrast_summary", "offline_localization_summary",
          "report_localization_summary", "offline_ranking_jaccard", "report_ranking_jaccard",
          "score_sensitivity_metrics", "score_sensitivity_fixed_time_localization")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


_HASH_CACHE = {}


def sha(path):
    # Cache only inside this invocation, and only while inode/content timestamps
    # are unchanged. Re-entering a stage always reauthenticates file bytes.
    path = Path(path).resolve()
    before = path.stat()
    fingerprint = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    if _HASH_CACHE.get(path, (None,))[0] == fingerprint:
        return _HASH_CACHE[path][1]
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require(fingerprint == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            f"Artifact changed while hashing: {path}")
    _HASH_CACHE[path] = (fingerprint, value)
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write(path, value, *, once=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if once and path.exists():
        require(read(path) == value, f"Immutable receipt differs: {path}")
        return value
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".receipt-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    try:
        if once:
            try:
                os.link(temporary, path)
            except FileExistsError:
                require(read(path) == value, f"Concurrent receipt differs: {path}")
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return value


def hashes(paths):
    return {str(Path(path).resolve()): sha(path) for path in paths}


def check_hashes(values):
    for path, expected in values.items():
        require(Path(path).is_file() and sha(path) == expected, f"Missing/changed artifact: {path}")


def artifact_rows(values):
    return [dict(path=path, sha256=value) for path, value in sorted(values.items())]


def matrix(block="all"):
    cells = [dict(family="main", input=view, mask=mask, access="ordinary")
             for view in ("controller", "copy", "B") for mask in ("frequency", "shared")]
    cells += [dict(family="access", input=view, mask="frequency", access=access)
              for view in ("controller", "copy") for access in ("visible", "hidden")]
    result = []
    for seed_index, seed in enumerate(SEEDS):
        for index, cell in enumerate(cells):
            if block != "all" and cell["family"] != block:
                continue
            suffix = cell["mask"] if cell["family"] == "main" else cell["access"]
            result.append(dict(id=f"{cell['family']}-{cell['input']}-{suffix}-{seed}", seed=seed,
                               gpu=str((index + seed_index) % 2), **cell))
    return result


def selections(results, data):
    paths = [results / "selection" / f"{key}.json" for key in ("window", "budget", "draws")]
    window, budget, draws = map(read, paths)
    require(window["length"] in (256, 512, 2048) and window["batch_size"] in (8, 16, 32), "Invalid normal L/batch selection")
    require(window["attack_predictions_read"] is False and draws["attack_predictions_read"] is False, "Selection used attacks")
    require(budget["chosen"] is True and budget["normal_only"] is True and budget["updates"] in (2000, 4000, 8000), "Budget not frozen")
    require(len(budget["cells"]) == 10 and len(draws["cells"]) == 10, "All ten pilot cells must inform U and draws")
    require(draws["draws"] in (8, 16), "Invalid draw count")
    require(window["data_manifest_sha256"] == sha(data / "manifest.json"), "Selection data changed")
    return dict(length=window["length"], batch_size=window["batch_size"], updates=budget["updates"],
                draws=draws["draws"], data_manifest_sha256=window["data_manifest_sha256"]), hashes(paths)


def source_freeze():
    paths = [HERE / name for name in SOURCE_NAMES]
    paths += [ROOT / "docs/collaboration" / name for name in
              ("EXPERIMENT_REDESIGN_2026-11-18.md", "EXPERIMENT_REDESIGN_REVIEW_2026-11-18.md")]
    paths += [ROOT / name for name in ("uv.lock", "pyproject.toml") if (ROOT / name).exists()]
    relative = [str(path.relative_to(ROOT)) for path in paths]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *relative], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL)
    require(subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *relative], cwd=ROOT).returncode == 0,
            "Commit inference/evaluation source and protocol before freezing checkpoints")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return commit, hashes(paths)


def completed_fit(folder, cell, common, sources, job_path):
    fit, status, history = (read(folder / name) for name in ("fit.json", "status.json", "history.json"))
    require(status.get("status") == "COMPLETED" and status.get("updates") == common["updates"], f"Unfinished formal fit: {folder}")
    for key in ("input", "mask", "access", "seed"):
        require(fit[key] == cell[key], f"Formal identity differs: {folder}/{key}")
    family = "main" if fit["family"] == "mask" else fit["family"]
    require(family == cell["family"] and fit["length"] == common["length"] and fit["updates"] == common["updates"], "Formal fit contract differs")
    require(fit["normal_only"] is True and fit["attack_arrays_read"] is False, "Formal fit is not normal-only")
    contract = fit["contract"]
    require(contract["batch_size"] == common["batch_size"] and contract["validation_every"] == 200 and contract["validation_draws"] == 8,
            "Formal batch/validation contract differs")
    require(contract["data_manifest_sha256"] == common["data_manifest_sha256"], "Formal data changed")
    for name, expected in contract["source_sha256"].items():
        require(sources[str(HERE / name)] == expected, f"Fit source changed: {name}")
    require([row["update"] for row in history] == list(range(200, common["updates"] + 1, 200)), "Incomplete checkpoint/validation trajectory")
    require(all(math.isfinite(row["validation_mse"]) for row in history), "Nonfinite validation history")
    winner = min(history, key=lambda row: (row["validation_mse"], row["update"]))
    require(fit["best_update"] == winner["update"] and fit["best_validation_mse"] == winner["validation_mse"], "Best checkpoint selection differs")
    result = {**cell, "fit_dir": str(folder), "checkpoints": {}}
    artifacts = hashes([folder / name for name in ("fit.json", "status.json", "history.json", "config.json")])
    for choice, prefix, update in (("best", "best", fit["best_update"]), ("terminal", "final", common["updates"])):
        filename = fit[f"{prefix}_checkpoint"]
        require(filename == f"checkpoint_{update:06d}.pt", "Checkpoint filename/update differs")
        path = folder / filename; expected = fit[f"{prefix}_checkpoint_sha256"]
        require(sha(path) == expected, f"Checkpoint changed: {path}")
        result["checkpoints"][choice] = dict(path=str(path), checkpoint_sha256=expected, update=update)
        artifacts[str(path)] = expected
    job = read(job_path)
    require(job.get("status") == "COMPLETED" and job.get("exit_code") == 0, f"Formal job did not complete: {job_path}")
    require(job.get("name") == f"fit-{cell['id']}", "Formal job identity differs")
    command = job["command"]
    require("--out" in command and Path(command[command.index("--out") + 1]).resolve() == folder.resolve(), "Formal job belongs to another fit")
    artifacts[str(job_path)] = sha(job_path)
    return result, artifacts


def freeze_checkpoints(package, results, data, baseline, block):
    if (package / "checkpoint_freeze.json").exists():
        frozen = load_package(package)
        for key, value in (("results_dir", str(results)), ("data_dir", str(data)),
                           ("baseline_dir", str(baseline)), ("block", block)):
            require(frozen[key] == value, f"Existing package {key} differs")
        check_hashes(frozen["input_sha256"])
        return frozen
    require(not list(package.glob("predictions/**/test*_evaluation_*")), "Attack outputs predate checkpoint freeze")
    require(not list(baseline.glob("*/test*_evaluation_*")), "Baseline attack outputs predate this package freeze")
    common, selection_hashes = selections(results, data)
    commit, sources = source_freeze()
    status = read(data / "status.json")
    require(status.get("status") == "COMPLETED" and status["manifest_sha256"] == common["data_manifest_sha256"], "Prepared data incomplete")
    artifacts = {**selection_hashes, **hashes([data / "manifest.json", data / "status.json"])}
    fits = []
    for cell in matrix(block):
        row, checked = completed_fit(results / "fits" / cell["id"], cell, common, sources,
                                     results / "jobs" / f"fit-{cell['id']}" / "receipt.json")
        fits.append(row); artifacts.update(checked)
    # Full analysis scope exists even when the explicitly authorized complete block is smaller.
    registry = dict(formal_fits=matrix(), choices=list(CHOICES), score="TIME",
        secondary_scoring="FREQ/JOINT and calibration-RMS, predeclared", records=[*NORMAL, *ATTACK],
        report_cadences=sorted({128, common["length"]}), fixed_reference="main-B-frequency, all13 eligible",
        detection_events=52, localization_events=13, family_mapping={"mask": "main", "access": "access"},
        block_permission="redesign14.2 step4; PROTOCOL step6; review2026-11-18 staged framework")
    package.mkdir(parents=True, exist_ok=True)
    catalogs = {}
    for choice in CHOICES:
        candidates = []
        for fit in fits:
            checkpoint = fit["checkpoints"][choice]
            prediction_dir = package / "predictions" / fit["id"] / checkpoint["checkpoint_sha256"][:16]
            candidates.append({key: fit[key] for key in ("id", "family", "input", "mask", "access", "seed", "gpu")}
                              | dict(checkpoint_choice=choice, checkpoint=checkpoint["path"],
                                     checkpoint_sha256=checkpoint["checkpoint_sha256"], prediction_dir=str(prediction_dir)))
        catalog = dict(length=common["length"], checkpoint_choice=choice, candidates=candidates)
        path = package / f"catalog-{choice}.json"; write(path, catalog, once=True); catalogs[str(path)] = sha(path)
    value = dict(schema_version=1, status="FROZEN", block=block, results_dir=str(results), data_dir=str(data),
        baseline_dir=str(baseline), package_dir=str(package), common=common, source_commit=commit,
        source_sha256=sources, input_sha256=artifacts, catalogs_sha256=catalogs, fits=fits,
        analysis_registry=registry, eligible_checkpoint_sha256=sorted({row["checkpoint_sha256"] for fit in fits for row in fit["checkpoints"].values()}),
        attack_inference_authorized=False, attack_performance_read=False)
    return write(package / "checkpoint_freeze.json", value, once=True)


def load_package(package):
    frozen = read(package / "checkpoint_freeze.json")
    require(frozen["status"] == "FROZEN" and frozen["package_dir"] == str(package), "Invalid package identity")
    require([row["id"] for row in frozen["fits"]] == [row["id"] for row in matrix(frozen["block"])], "Incomplete frozen factorial")
    check_hashes(frozen["source_sha256"])
    check_hashes(frozen["catalogs_sha256"])
    # Recheck source/normal decisions immediately; large checkpoint bytes are
    # authenticated at initial freeze, per task, and the final attack barrier.
    check_hashes({path: value for path, value in frozen["input_sha256"].items() if not path.endswith(".pt")})
    return frozen


def catalog_path(package, choice):
    return package / f"catalog-{choice}.json"


def unique_candidates(package):
    entries = {}
    for choice in CHOICES:
        for row in read(catalog_path(package, choice))["candidates"]:
            key = (row["id"], row["checkpoint_sha256"])
            if key in entries:
                require(entries[key]["prediction_dir"] == row["prediction_dir"], "Duplicate checkpoint path differs")
            else:
                entries[key] = row
    return list(entries.values())


def baseline_ids():
    return {f"{kind}-{view}-{seed}" for view in ("B", "controller", "copy")
            for kind, seed in [("pca", 0), *[("iforest", seed) for seed in SEEDS]]} | {"loo-B-0"}


def verified_outputs(task):
    """Return output hashes only after a native terminal receipt and exact schema checks."""
    expected = task["expected"]; anchor = Path(expected["anchor"])
    if not anchor.exists():
        return None
    receipt = read(anchor); products = hashes([anchor]); kind = task["kind"]
    if kind == "prediction":
        if receipt.get("status") in ("RUNNING", "FAILED"):
            return None
        require(receipt.get("status") == "COMPLETED" and receipt.get("label_arrays_read") is False, f"Prediction incomplete: {anchor}")
        contract = receipt["contract"]
        for key, value in expected["contract"].items():
            require(contract.get(key) == value, f"Prediction contract changed: {anchor}/{key}")
        require(receipt["diagnostics"]["R_equals_L_replay"]["exact_on_common_support"] is True, "R=L replay failed")
        modes = expected["contract"]["modes"]
        require(len(receipt["artifacts"]) == len(modes) and {row["mode"] for row in receipt["artifacts"]} == set(modes), "Prediction mode incomplete")
        for row in receipt["artifacts"]:
            filename = f"{contract['record']}_{contract['split']}_{row['mode']}.npz"
            require(row["path"] == filename and row["points"] > 0 and row["reports"] > 0, "Prediction support/path invalid")
            products[str(anchor.parent / filename)] = row["sha256"]
    elif kind == "baseline-fit":
        require(receipt["data_manifest_sha256"] == expected["data_sha"] and receipt["length"] == expected["length"]
                and receipt["attack_performance_read"] is False, "Baseline normal fit contract differs")
        require(len(receipt["candidates"]) == 13 and {row["id"] for row in receipt["candidates"]} == baseline_ids(), "Baseline matrix incomplete")
        for row in receipt["candidates"]:
            folder = anchor.parent / row["id"]; fit = read(folder / "fit.json")
            require(fit["id"] == row["id"] and fit["length"] == expected["length"] and fit["threshold_quantile"] == .99, "Baseline identity/threshold differs")
            require(math.isfinite(fit["threshold"]) and fit["calibration_points"] > 0, "Baseline calibration incomplete")
            require(len(fit["normal_artifacts"]) == 4 and {(x["record"], x["split"]) for x in fit["normal_artifacts"]} == set(NORMAL), "Baseline normal support incomplete")
            products[str(folder / "fit.json")] = row["fit_sha256"]
            products[str(folder / "model.joblib")] = row["model_sha256"]
            for artifact in fit["normal_artifacts"]:
                name = f"{artifact['record']}_{artifact['split']}_offline.npz"
                require(artifact["path"] == name, "Baseline artifact path differs")
                products[str(folder / name)] = artifact["sha256"]
    elif kind == "calibration":
        require(receipt["data_manifest_sha256"] == expected["data_sha"] and receipt["catalog_sha256"] == expected["catalog_sha"]
                and receipt["attack_performance_read"] is False, "Calibration identity differs")
        require(set(receipt["candidates"]) == set(expected["inputs"]), "Calibration candidates incomplete")
        for identifier, candidate in receipt["candidates"].items():
            require(candidate["input_sha256"] == expected["inputs"][identifier], "Calibration normal inputs differ")
            require(set(candidate["reports"]) == set(expected["cadences"]) and math.isfinite(candidate["point_threshold"]), "Calibration reports/point threshold incomplete")
            for report in candidate["reports"].values():
                require({row["quantile"] for row in report["operating_points"]} == {.9,.95,.975,.99,.995}, "Calibration quantile grid incomplete")
            products.update(candidate["input_sha256"])
    elif kind == "baseline-predict":
        require(receipt["freeze_sha256"] == expected["freeze_sha"] and receipt["label_values_read"] is False, "Baseline prediction barrier differs")
        require(len(receipt["products"]) == 26 and {(row["id"], row["record"]) for row in receipt["products"]}
                == {(ident, record) for ident in baseline_ids() for record, _ in ATTACK}, "Baseline predictions incomplete")
        for row in receipt["products"]:
            filename = f"{row['id']}/{row['record']}_evaluation_offline.npz"
            require(row["path"] == filename, "Baseline prediction path differs")
            products[str(anchor.parent / filename)] = row["sha256"]
    elif kind == "evaluation":
        for key in ("data_manifest_sha256", "catalog_sha256", "calibration_sha256", "freeze_sha256"):
            require(receipt.get(key) == expected[key], f"Evaluation barrier differs: {key}")
        require(receipt["all_predictions_precede_label_load"] is True and receipt["expected_events"] == 52
                and receipt["expected_eligible_events"] == 13, "Evaluation population/barrier differs")
        require(receipt["prediction_sha256"] == expected["attack_inputs"], "Evaluation attack inputs differ")
        require(set(TABLES) <= set(receipt["table_sha256"]), "Evaluation tables incomplete")
        for name, value in receipt["table_sha256"].items():
            require(Path(name).name == name, "Invalid evaluation table name")
            products[str(anchor.parent / f"{name}.csv")] = value
    elif kind == "baseline-evaluate":
        require(receipt["complete_before_label_load"] is True and receipt["expected_events"] == 52
                and receipt["prediction_manifest_sha256"] == expected["prediction_manifest_sha256"], "Baseline evaluation incomplete")
        products.update(hashes([anchor.parent / f"{name}.csv" for name in
                               ("baseline_metrics", "baseline_events", "baseline_localization")]))
    else:
        raise ValueError(f"Unknown task kind {kind}")
    check_hashes(products)
    return products


def completed(task, package):
    """A submission ledger is deliberately NOT completion evidence."""
    check_hashes(task["guards"])
    path = package / "completion" / f"{task['name']}.json"
    if path.exists():
        previous = read(path)
        require(previous["status"] == "COMPLETED" and previous["task_sha256"] == digest(task), "Task receipt differs")
        check_hashes({row["path"]: row["sha256"] for row in previous["artifacts"]})
    products = verified_outputs(task)
    if products is None:
        require(not path.exists(), "Completed receipt lost its output anchor")
        return None
    task_path = package / "tasks" / f"{task['name']}.json"
    if task_path.is_file():
        products[str(task_path)] = sha(task_path)
    result = dict(status="COMPLETED", task_sha256=digest(task), kind=task["kind"],
                  artifacts=artifact_rows(products), verified_native_terminal_receipt=True)
    write(path, result, once=True)
    return {**task["guards"], **products, str(path): sha(path)}


def prepared_input_guards(frozen, kind, expected):
    """Expected byte hashes for exactly the prepared files read by this stage.

    Labels/events are hashed only for evaluation tasks, after all attack
    predictions have completed. Hashing never parses or inspects label values.
    The scaler/splits/target names used by these readers live in manifest.json.
    """
    data = Path(frozen["data_dir"]).resolve()
    require(sha(data / "manifest.json") == frozen["common"]["data_manifest_sha256"], "Prepared manifest changed")
    inventory = read(data / "manifest.json")["array_sha256"]
    names = []
    if kind == "prediction":
        contract = expected["contract"]
        names = [f"{contract['record']}/{contract['input']}.npy", f"{contract['record']}/timestamps.npy"]
    elif kind in ("baseline-fit", "baseline-predict"):
        records = ("train1", "train2", "train3", "train4") if kind == "baseline-fit" else ("test1", "test2")
        names = [f"{record}/{view}.npy" for record in records for view in ("B", "controller", "copy")]
    elif kind in ("evaluation", "baseline-evaluate"):
        names = ["events.csv", "test1/labels.npy", "test2/labels.npy",
                 *[f"{record}/timestamps.npy" for record in ("train3", "train4", "test1", "test2")]]
    elif kind != "calibration":
        raise ValueError(f"Unknown prepared input contract: {kind}")
    result = {}
    for name in names:
        path = (data / name).resolve()
        require(path.is_relative_to(data) and name in inventory, f"Prepared input absent from manifest: {name}")
        value = inventory[name]
        require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
                f"Invalid prepared SHA: {name}")
        result[str(path)] = value
    return result


def task_spec(package, frozen, kind, command, expected, gpu="cpu", extra_guards=None, partial_globs=()):
    prepared = prepared_input_guards(frozen, kind, expected)
    guards = {**frozen["source_sha256"], **hashes([package / "checkpoint_freeze.json", Path(frozen["data_dir"]) / "manifest.json"]),
              **(extra_guards or {}), **prepared}
    task = dict(kind=kind, command=list(map(str, command)), gpu=str(gpu), threads=2, scheduler_slots=1, guards=guards,
                prepared_input_sha256=prepared, expected=expected, partial_globs=list(map(str, partial_globs)))
    task["name"] = f"inference-{kind}-{digest(task)[:20]}"
    write(package / "tasks" / f"{task['name']}.json", task, once=True)
    return task


def python_command(module, *arguments):
    return [str(ROOT / ".venv/bin/python"), "-m", f"experiments.redesign20261118.{module}", *map(str, arguments)]


def prediction_tasks(package, frozen, attack=False):
    data = Path(frozen["data_dir"]); common = frozen["common"]
    manifest = read(data / "manifest.json")
    barrier = package / ("attack_freeze.json" if attack else "checkpoint_freeze.json")
    tasks = []
    for candidate in unique_candidates(package):
        for record, split in ATTACK if attack else NORMAL:
            folder = Path(candidate["prediction_dir"])
            modes = ["offline", *[f"R{value}" for value in sorted({128, common["length"]})]]
            contract = dict(record=record, split=split, checkpoint_sha256=candidate["checkpoint_sha256"],
                seed=candidate["seed"], input=candidate["input"], mask=candidate["mask"], access=candidate["access"],
                length=common["length"], draws=common["draws"], modes=modes,
                data_manifest_sha256=common["data_manifest_sha256"], freeze_sha256=sha(barrier),
                source_sha256={name: frozen["source_sha256"][str(HERE / name)] for name in
                               ("model.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py")},
                input_sha256={f"{record}/{name}": manifest["array_sha256"][f"{record}/{name}"]
                              for name in (f"{candidate['input']}.npy", "timestamps.npy")})
            command = python_command("predict", "--data-dir", data, "--checkpoint", candidate["checkpoint"],
                "--record", record, "--split", split, "--out", folder, "--mode", "both", "--periods", 128, common["length"],
                "--draws", common["draws"], "--batch-size", common["batch_size"], "--window-batch-size", common["batch_size"],
                "--threads", 2, "--device", "cuda", "--freeze", barrier)
            task = task_spec(package, frozen, "prediction", command,
                dict(anchor=str(folder / f"{record}_{split}_prediction_manifest.json"), contract=contract), candidate["gpu"],
                {candidate["checkpoint"]: candidate["checkpoint_sha256"], **hashes([barrier])},
                [folder / f"{record}_{split}_*"])
            tasks.append(task)
    return tasks


def baseline_task(package, frozen, stage, extra_guards=None):
    folder = Path(frozen["baseline_dir"]); data = frozen["data_dir"]
    common = frozen["common"]; guards = dict(extra_guards or {})
    if stage == "fit":
        command = python_command("evaluate", "baselines-fit", "--data-dir", data, "--out", folder,
                                 "--length", common["length"], "--threads", 2)
        expected = dict(anchor=str(folder / "baseline_fit_manifest.json"), data_sha=common["data_manifest_sha256"], length=common["length"])
        partial = [folder]
    elif stage == "predict":
        barrier = package / "attack_freeze.json"; guards.update(hashes([barrier]))
        command = python_command("evaluate", "baselines-predict", "--data-dir", data, "--out", folder, "--freeze", barrier)
        expected = dict(anchor=str(folder / "baseline_prediction_manifest.json"), freeze_sha=sha(barrier))
        partial = [folder / "*" / "test*_evaluation_offline.npz"]
    else:
        output = package / "evaluation-baselines"
        command = python_command("evaluate", "baselines-evaluate", "--data-dir", data, "--baseline-dir", folder, "--out", output)
        expected = dict(anchor=str(output / "receipt.json"), prediction_manifest_sha256=sha(folder / "baseline_prediction_manifest.json"))
        partial = [output]
    return task_spec(package, frozen, f"baseline-{stage}", command, expected, extra_guards=guards, partial_globs=partial)


def require_completed(tasks, package):
    artifacts = {}
    for task in tasks:
        checked = completed(task, package)
        require(checked is not None, f"Stage blocked by unfinished output: {task['name']}")
        artifacts.update(checked)
    return artifacts


def calibration_tasks(package, frozen, normal_artifacts):
    tasks = []
    for choice in CHOICES:
        path = catalog_path(package, choice); catalog = read(path)
        inputs = {row["id"]: {str(Path(row["prediction_dir"]) / f"{record}_calibration_{mode}.npz"):
            normal_artifacts[str(Path(row["prediction_dir"]) / f"{record}_calibration_{mode}.npz")]
            for record in ("train1", "train2") for mode in ["offline", *[f"R{x}" for x in sorted({128, catalog["length"]})]]}
            for row in catalog["candidates"]}
        output = package / f"calibration-{choice}.json"
        command = python_command("evaluate", "calibrate", "--data-dir", frozen["data_dir"], "--catalog", path, "--out", output)
        expected = dict(anchor=str(output), data_sha=frozen["common"]["data_manifest_sha256"], catalog_sha=sha(path),
                        inputs=inputs, cadences=[str(x) for x in sorted({128, catalog["length"]})])
        tasks.append(task_spec(package, frozen, "calibration", command, expected,
                               extra_guards={**normal_artifacts, **hashes([path])}, partial_globs=[output]))
    return tasks


def freeze_attacks(package, frozen):
    # Hash every frozen selected+terminal checkpoint again at the attack barrier.
    check_hashes(frozen["input_sha256"])
    normal = require_completed(prediction_tasks(package, frozen), package)
    calibration = require_completed(calibration_tasks(package, frozen, normal), package)
    baseline = require_completed([baseline_task(package, frozen, "fit")], package)
    guards = {**normal, **calibration, **baseline, **frozen["catalogs_sha256"]}
    barrier = dict(status="FROZEN", allow_attack_evaluation=True, block=frozen["block"],
        data_manifest_sha256=frozen["common"]["data_manifest_sha256"],
        checkpoint_freeze_sha256=sha(package / "checkpoint_freeze.json"),
        eligible_checkpoint_sha256=frozen["eligible_checkpoint_sha256"],
        baseline_fit_manifest_sha256=sha(Path(frozen["baseline_dir"]) / "baseline_fit_manifest.json"),
        normal_artifact_sha256=guards, all_block_checkpoints_and_normal_thresholds_frozen=True,
        catalog_calibration_sha256={choice:dict(catalog_sha256=sha(catalog_path(package, choice)),
            calibration_sha256=sha(package / f"calibration-{choice}.json")) for choice in CHOICES},
        attack_performance_read=False)
    write(package / "attack_freeze.json", barrier, once=True)
    for choice in CHOICES:
        write(package / f"evaluation-freeze-{choice}.json", dict(allow_attack_evaluation=True,
            data_manifest_sha256=barrier["data_manifest_sha256"], **barrier["catalog_calibration_sha256"][choice],
            attack_freeze_sha256=sha(package / "attack_freeze.json"), eligible_checkpoint_sha256=barrier["eligible_checkpoint_sha256"]), once=True)
    return barrier


def attack_barrier(package, frozen):
    require((package / "attack_freeze.json").exists(), "Run freeze-attacks after all normal outputs and calibrations complete")
    barrier = read(package / "attack_freeze.json")
    require(barrier == freeze_attacks(package, frozen), "Attack freeze differs from completed normal evidence")
    return barrier


def evaluation_tasks(package, frozen, attack_artifacts, baseline_artifacts):
    normal_artifacts = read(package / "attack_freeze.json")["normal_artifact_sha256"]
    tasks = []
    for choice in CHOICES:
        catalog = catalog_path(package, choice); calibration = package / f"calibration-{choice}.json"
        barrier = package / f"evaluation-freeze-{choice}.json"; output = package / f"evaluation-{choice}"
        inputs = {str(Path(row["prediction_dir"]) / f"{record}_evaluation_{mode}.npz"):
                  attack_artifacts[str(Path(row["prediction_dir"]) / f"{record}_evaluation_{mode}.npz")]
                  for row in read(catalog)["candidates"] for record, _ in ATTACK
                  for mode in ["offline", *[f"R{x}" for x in sorted({128, frozen["common"]["length"]})]]}
        command = python_command("evaluate", "evaluate", "--data-dir", frozen["data_dir"], "--catalog", catalog,
            "--calibration", calibration, "--freeze", barrier, "--baseline-dir", frozen["baseline_dir"], "--out", output)
        expected = dict(anchor=str(output / "evaluation_receipt.json"), data_manifest_sha256=frozen["common"]["data_manifest_sha256"],
            catalog_sha256=sha(catalog), calibration_sha256=sha(calibration), freeze_sha256=sha(barrier), attack_inputs=inputs)
        tasks.append(task_spec(package, frozen, "evaluation", command, expected,
            extra_guards={**normal_artifacts, **attack_artifacts, **baseline_artifacts, **hashes([catalog, calibration, barrier])}, partial_globs=[output]))
    tasks.append(baseline_task(package, frozen, "evaluate", {**normal_artifacts, **baseline_artifacts}))
    return tasks


def validate_task(task):
    payload = {key: value for key, value in task.items() if key != "name"}
    require(task["name"] == f"inference-{task['kind']}-{digest(payload)[:20]}", "Task manifest changed after planning")


def partial_outputs(task):
    return [path for pattern in task["partial_globs"] for path in glob.glob(pattern)]


def run_task(package, task_name):
    task = read(package / "tasks" / f"{task_name}.json")
    require(task["name"] == task_name, "Task name differs")
    validate_task(task)
    lock = package / "tasks" / f"{task_name}.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if completed(task, package) is not None:
            return dict(status="ALREADY_VERIFIED", task=task_name)
        leftovers = partial_outputs(task)
        require(not leftovers, f"Unfinished output is preserved; resolve before retry: {leftovers[:4]}")
        subprocess.run(task["command"], cwd=ROOT, check=True)
        require(completed(task, package) is not None, "Command exited without a verified terminal output")
    return dict(status="COMPLETED", task=task_name)


def socket_for(gpu):
    require(gpu in ("0", "1", "cpu"), "Queue must name physical GPU0/GPU1 or CPU")
    return f"/tmp/catch-redesign-20261118-{'cpu' if gpu == 'cpu' else 'gpu' + gpu}.sock"


def tsp(args, gpu):
    return subprocess.check_output(["tsp", *args], cwd=ROOT,
        env=dict(os.environ, TS_SOCKET=socket_for(gpu)), text=True, timeout=30).strip()


def submit(task, package, dry_run=False):
    validate_task(task)
    if completed(task, package) is not None:
        return dict(name=task["name"], status="VERIFIED_COMPLETED")
    if dry_run:
        return dict(name=task["name"], status="PLANNED", gpu=task["gpu"], command=task["command"])
    path = package / "submissions" / f"{task['name']}.json"
    job_path = OUT / "jobs" / task["name"] / "receipt.json"
    worker = python_command("inference_control", "run-task", "--package-dir", package, "--task", task["name"])
    if path.exists():
        old = read(path)
        require(old["task_sha256"] == digest(task), "Submission refers to another task")
        require(old["state"] == "SUBMITTED", f"Ambiguous submission intent; reconcile explicitly: {path}")
        state = tsp(["-s", str(old["tsp_id"])], task["gpu"]).lower()
        require(state in ("queued", "running"), f"Submission is not live and has no verified result: {state}")
        if job_path.exists():
            receipt = read(job_path)
            require(receipt["command"] == worker and receipt["gpu"] == task["gpu"], "Job command/device differs")
            require(receipt["status"] == "RUNNING" and state == "running", f"Job terminated or lost without verified output: {job_path}")
        return dict(name=task["name"], status=state.upper(), tsp_id=old["tsp_id"])
    require(not job_path.parent.exists(), "Job directory exists without controller ledger; inspect before recovery")
    require(not partial_outputs(task), "Unfinished outputs exist without a live submission; preserve and inspect them")
    capacity = int(tsp(["-S"], task["gpu"]))
    require(capacity > 0, "Configured physical GPU/CPU queue capacity must be positive")
    require(task["scheduler_slots"] == 1, "Each inference task must request exactly one configured queue slot")
    require(f"[{task['name']}]" not in tsp(["-l"], task["gpu"]), "Queue already contains task; recover its submission intent")
    value = dict(state="INTENT", name=task["name"], task_sha256=digest(task), gpu=task["gpu"],
        socket=socket_for(task["gpu"]), worker_command=worker,
        configured_queue_capacity=capacity, requested_slots=1,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(path, value, once=True)  # durable before enqueue: an interrupted submission cannot double-run
    argv = ["-L", task["name"], "-N", "1", *python_command("job", "--name", task["name"], "--gpu", task["gpu"], "--threads", 2, "--", *worker)]
    identifier = tsp(argv, task["gpu"])
    require(identifier.isdigit(), f"Uncertain tsp response; reconcile intent: {identifier}")
    value.update(state="SUBMITTED", tsp_id=int(identifier)); write(path, value)
    return dict(name=task["name"], status="SUBMITTED", tsp_id=int(identifier), gpu=task["gpu"])


def reconcile(package, name, identifier):
    task = read(package / "tasks" / f"{name}.json")
    path = package / "submissions" / f"{name}.json"; intent = read(path)
    require(intent["task_sha256"] == digest(task), "Submission intent differs")
    rows = [line for line in tsp(["-l"], task["gpu"]).splitlines() if line.split() and line.split()[0] == str(identifier)]
    require(len(rows) == 1 and f"[{name}]" in rows[0], "TSP job does not carry the exact immutable task label")
    require(intent["state"] == "INTENT" or intent.get("tsp_id") == identifier, "Already reconciled to another job")
    intent.update(state="SUBMITTED", tsp_id=identifier); write(path, intent)
    return intent


def complete_package(package, frozen, tasks, prerequisite_artifacts):
    outputs = require_completed(tasks, package)
    all_files = {**prerequisite_artifacts, **outputs, **frozen["source_sha256"], **frozen["input_sha256"],
                 **frozen["catalogs_sha256"], **hashes([package / "checkpoint_freeze.json", package / "attack_freeze.json",
                    *[package / f"evaluation-freeze-{choice}.json" for choice in CHOICES]])}
    for path in sorted((package / "submissions").glob("*.json")) if (package / "submissions").exists() else []:
        ledger = read(path); job_path = OUT / "jobs" / ledger["name"] / "receipt.json"
        receipt = read(job_path)
        require(ledger["state"] == "SUBMITTED" and receipt.get("status") == "COMPLETED" and receipt.get("exit_code") == 0,
                f"Controller job has not completed: {job_path}")
        all_files.update(hashes([path, job_path]))
    check_hashes(all_files)
    result = dict(status="COMPLETED", scope="industrial_inference_evaluation", final_main_package=False,
        block=frozen["block"], formal_fits=len(frozen["fits"]), checkpoint_choices=list(CHOICES),
        unique_checkpoint_predictions=len(unique_candidates(package)), baseline_candidates=13,
        label_values_read_by_controller=False, artifacts=artifact_rows(all_files))
    return write(package / "package_receipt.json", result, once=True)


def operate(args):
    package = (args.package_dir or args.results_dir / "inference" / args.block).resolve()
    if args.stage == "run-task":
        require(args.task is not None, "run-task needs --task")
        return run_task(package, args.task)
    if args.stage == "reconcile":
        require(args.task is not None and args.tsp_id is not None, "reconcile needs --task and --tsp-id")
        return reconcile(package, args.task, args.tsp_id)
    package.mkdir(parents=True, exist_ok=True)
    with (package / ".controller.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if args.stage == "freeze-checkpoints":
            return freeze_checkpoints(package, args.results_dir.resolve(), (args.data_dir or args.results_dir / "prepared-v2").resolve(),
                (args.baseline_dir or package / "baselines").resolve(), args.block)
        frozen = load_package(package)
        normal_tasks = prediction_tasks(package, frozen)
        fit_task = baseline_task(package, frozen, "fit")
        if args.stage == "normal-submit":
            tasks = normal_tasks
        elif args.stage == "baselines-submit":
            tasks = [fit_task]
        elif args.stage == "calibration-submit":
            normal = require_completed(normal_tasks, package)
            tasks = calibration_tasks(package, frozen, normal)
        elif args.stage == "freeze-attacks":
            return freeze_attacks(package, frozen)
        else:
            barrier = attack_barrier(package, frozen)
            attack_tasks = prediction_tasks(package, frozen, attack=True)
            baseline_predict = baseline_task(package, frozen, "predict", barrier["normal_artifact_sha256"])
            if args.stage == "attack-submit":
                tasks = [*attack_tasks, baseline_predict]
            else:
                attack = require_completed(attack_tasks, package)
                baseline = require_completed([baseline_predict], package)
                tasks = evaluation_tasks(package, frozen, attack, baseline)
                if args.stage == "complete":
                    return complete_package(package, frozen, tasks, {**barrier["normal_artifact_sha256"], **attack, **baseline})
        rows = [submit(task, package, args.dry_run) for task in tasks]
        return dict(stage=args.stage, status="VERIFIED_COMPLETED" if all(row["status"] == "VERIFIED_COMPLETED" for row in rows)
                    else ("PLANNED" if args.dry_run else "PENDING"), tasks=rows)


def self_test():
    checks = []
    require(len(matrix()) == 30 and len(matrix("main")) == 18 and len(matrix("access")) == 12, "Factorial cardinality")
    require(all(row["family"] in ("main", "access") for row in matrix()), "mask leaked into catalog")
    checks.append("complete_30_fit_registry_and_family_mapping")
    require({socket_for(gpu) for gpu in ("0", "1", "cpu")} == {
        "/tmp/catch-redesign-20261118-gpu0.sock", "/tmp/catch-redesign-20261118-gpu1.sock", "/tmp/catch-redesign-20261118-cpu.sock"}, "Physical queue identity")
    checks.append("separate_physical_card_queues")
    with tempfile.TemporaryDirectory(prefix="catch-controller-fixture-") as temporary:
        root = Path(temporary); output = root / "output"; output.mkdir()
        anchor = output / "r_calibration_prediction_manifest.json"
        contract = dict(record="r", split="calibration", modes=["offline", "R128", "R256"])
        task = dict(name="fixture", kind="prediction", guards={}, expected=dict(anchor=str(anchor), contract=contract))
        require(completed(task, root) is None, "Missing output accepted")
        write(root / "submissions/fixture.json", dict(state="SUBMITTED", tsp_id=7))
        require(completed(task, root) is None, "Submission ledger was mistaken for completion")
        checks.append("submission_is_not_completion")
        artifacts = []
        for mode in contract["modes"]:
            path = output / f"r_calibration_{mode}.npz"; path.write_bytes(b"tagged fixture, not array data")
            artifacts.append(dict(path=path.name, mode=mode, sha256=sha(path), points=1, reports=1))
        receipt = dict(status="RUNNING", label_arrays_read=False, contract=contract, artifacts=artifacts,
                       diagnostics=dict(R_equals_L_replay=dict(exact_on_common_support=True)))
        write(anchor, receipt)
        def rejects(call):
            try:
                call()
            except (ValueError, FileNotFoundError):
                return
            raise AssertionError("Invalid fixture accepted")
        require(completed(task, root) is None, "Running prediction was accepted as complete")
        rejects(lambda: require_completed([task], root)); checks.append("unfinished_prediction_rejected")
        receipt["status"] = "COMPLETED"; write(anchor, receipt)
        require(completed(task, root) is not None, "Complete prediction rejected")
        require(completed(task, root) is not None, "Verified rerun not idempotent")
        checks.append("complete_receipt_and_bytes_idempotent")
        (output / artifacts[0]["path"]).write_bytes(b"tampered")
        rejects(lambda: completed(task, root)); checks.append("changed_output_rejected")
        write(root / "immutable.json", {"choice": "best"}, once=True)
        rejects(lambda: write(root / "immutable.json", {"choice": "terminal"}, once=True))
        checks.append("freeze_is_immutable")
        require(len(baseline_ids()) == 13, "Baseline matrix")
        checks.append("all13_cpu_baselines_required")
        # These are text fixtures for command/metadata checks; no tensor/model
        # loader or array reader participates in the controller's self-test.
        package = root / "package"; data = root / "data"; package.mkdir(); data.mkdir()
        source_names = ("model.py", "train.py", "data.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py")
        sources = hashes([HERE / name for name in source_names])
        inventory = {}
        for record, _ in [*NORMAL, *ATTACK]:
            for name in ("B.npy", "controller.npy", "copy.npy", "timestamps.npy", *(["labels.npy"] if record.startswith("test") else [])):
                path = data / record / name; path.parent.mkdir(exist_ok=True)
                path.write_bytes(f"tagged byte-hash fixture {record}/{name}".encode())
                inventory[f"{record}/{name}"] = sha(path)
        (data / "events.csv").write_text("tagged event-byte fixture\n")
        inventory["events.csv"] = sha(data / "events.csv")
        write(data / "manifest.json", dict(array_sha256=inventory))
        common = dict(length=256, updates=2000, batch_size=16, draws=16, data_manifest_sha256=sha(data / "manifest.json"))
        checkpoint = root / "checkpoint_002000.pt"; checkpoint.write_bytes(b"synthetic checkpoint fixture")
        candidate = dict(matrix("main")[2], checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                         prediction_dir=str(package / "predictions/B"))
        candidate.update(input="B", id="main-B-frequency-2021", mask="frequency")
        for choice in CHOICES:
            write(catalog_path(package, choice), dict(length=256, candidates=[candidate]))
        frozen = dict(source_sha256=sources, data_dir=str(data), common=common)
        write(package / "checkpoint_freeze.json", frozen)
        require(len(unique_candidates(package)) == 1, "Identical best/terminal checkpoint was not shared")
        checks.append("identical_checkpoints_share_predictions")
        normal_tasks = prediction_tasks(package, frozen)
        require(len(normal_tasks) == 4, "Normal record plan incomplete")
        for item in normal_tasks:
            validate_task(item)
            command = item["command"]
            require(command[command.index("--freeze")+1] == str(package / "checkpoint_freeze.json"), "Normal checkpoint freeze not propagated")
            require(command[command.index("--batch-size")+1] == "16" and command[command.index("--draws")+1] == "16", "Selected settings not propagated")
        checks.append("normal_commands_carry_frozen_settings")
        rejects(lambda: prediction_tasks(package, frozen, attack=True))
        write(package / "attack_freeze.json", dict(allow_attack_evaluation=True))
        attack_tasks = prediction_tasks(package, frozen, attack=True)
        require(len(attack_tasks) == 2, "Attack record plan incomplete")
        for item in attack_tasks:
            command = item["command"]
            require(command[command.index("--freeze")+1] == str(package / "attack_freeze.json"), "Attack barrier not passed to predict")
        checks.append("attack_commands_require_and_pass_attack_freeze")
        changed = dict(attack_tasks[0], gpu="cpu")
        rejects(lambda: validate_task(changed)); checks.append("task_mutation_rejected")
        from unittest.mock import patch
        calls, queued, fake_capacity = [], [False], [3]
        queued_task = normal_tasks[0]
        def fake_tsp(arguments, gpu):
            calls.append(arguments)
            if arguments == ["-S"]:
                return str(fake_capacity[0])
            if arguments == ["-l"]:
                return f"19 queued fixture [{queued_task['name']}]" if queued[0] else "ID State Command"
            if arguments[0] == "-L":
                queued[0] = True
                return "19"
            if arguments == ["-s", "19"]:
                return "queued"
            raise AssertionError(f"Unexpected fake queue call: {arguments}")
        with patch(f"{__name__}.tsp", side_effect=fake_tsp):
            require(submit(queued_task, package)["status"] == "SUBMITTED", "First fake submission failed")
            require(submit(queued_task, package)["status"] == "QUEUED", "Queued task was not left pending")
            require(sum(row[0] == "-L" for row in calls) == 1, "Idempotent submission duplicated a task")
            submitted = next(row for row in calls if row[0] == "-L")
            require(submitted[submitted.index("-N")+1] == "1", "Task did not request exactly one queue slot")
            fake_capacity[0] = 0
            rejects(lambda: submit(normal_tasks[1], package))
            fake_capacity[0] = 3
            require(sum(row[0] == "-L" for row in calls) == 1, "Zero-capacity queue received a task")
            checks.append("S3_capacity_accepted_one_slot_per_task_S0_rejected")
            rejects(lambda: require_completed([queued_task], package))
            checks.append("queued_job_not_resubmitted_or_completed")
            ledger = package / "submissions" / f"{queued_task['name']}.json"
            uncertain = read(ledger); uncertain["state"] = "INTENT"; write(ledger, uncertain)
            rejects(lambda: submit(queued_task, package))
            reconcile(package, queued_task["name"], 19)
            require(read(ledger)["state"] == "SUBMITTED", "Exact-label reconciliation failed")
            require(sum(row[0] == "-L" for row in calls) == 1, "Reconciliation resubmitted work")
            checks.append("uncertain_enqueue_requires_explicit_reconciliation")
        cell = candidate; folder = root / "fit"; folder.mkdir()
        history = [dict(update=update, validation_mse=3.0 if update == 200 else 2.0) for update in range(200, 2001, 200)]
        for update in (400, 2000):
            (folder / f"checkpoint_{update:06d}.pt").write_text(f"fixture update {update}")
        fit = {key:cell[key] for key in ("input", "mask", "access", "seed")}
        fit.update(family="mask", length=256, updates=2000, normal_only=True, attack_arrays_read=False,
            best_update=400, best_validation_mse=2.0, best_checkpoint="checkpoint_000400.pt", final_checkpoint="checkpoint_002000.pt",
            best_checkpoint_sha256=sha(folder / "checkpoint_000400.pt"), final_checkpoint_sha256=sha(folder / "checkpoint_002000.pt"),
            contract=dict(batch_size=16, validation_every=200, validation_draws=8, data_manifest_sha256=common["data_manifest_sha256"],
                          source_sha256={name:sources[str(HERE / name)] for name in ("model.py", "train.py", "data.py", "inference.py")}))
        for name, value in (("fit.json", fit), ("status.json", dict(status="COMPLETED", updates=2000)),
                            ("history.json", history), ("config.json", {})):
            write(folder / name, value)
        job = root / "job.json"
        write(job, dict(status="COMPLETED", exit_code=0, name=f"fit-{cell['id']}", command=["--out",str(folder)]))
        chosen, _ = completed_fit(folder, cell, common, sources, job)
        require(chosen["checkpoints"]["best"]["update"] == 400 and chosen["checkpoints"]["terminal"]["update"] == 2000,
                "Best/terminal identities collapsed")
        fit["best_update"] = 600; write(folder / "fit.json", fit)
        rejects(lambda: completed_fit(folder, cell, common, sources, job))
        checks.append("normal_best_earlier_tie_and_terminal_U_checked")
        normal_inputs = prepared_input_guards(frozen, "baseline-fit", {})
        attack_inputs = prepared_input_guards(frozen, "baseline-predict", {})
        evaluation_inputs = prepared_input_guards(frozen, "evaluation", {})
        require(len(normal_inputs) == 12 and len(attack_inputs) == 6 and len(evaluation_inputs) == 7, "Prepared stage input matrix incomplete")
        require(not any("labels" in name or name.endswith("events.csv") for name in [*normal_inputs, *attack_inputs]),
                "Labels/events crossed the prediction stage barrier")
        checks.append("stage_specific_prepared_inputs_and_label_barrier")
        manifest_hash = sha(data / "manifest.json")
        for relative, guards, label in (("train1/B.npy", normal_inputs, "view"),
                ("test1/labels.npy", evaluation_inputs, "labels"), ("events.csv", evaluation_inputs, "events")):
            path = data / relative; original = path.read_bytes()
            check_hashes(guards)
            path.write_bytes(b"changed bytes with unchanged prepared manifest")
            require(sha(data / "manifest.json") == manifest_hash, "Tamper fixture changed its manifest")
            rejects(lambda: check_hashes(guards))
            path.write_bytes(original); check_hashes(guards)
            checks.append(f"changed_{label}_bytes_with_unchanged_manifest_rejected")
    return dict(status="PASSED", data_origin="synthetic_fixture", checks=checks,
                submissions_made=0, attack_arrays_opened=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("freeze-checkpoints", "normal-submit", "baselines-submit", "calibration-submit",
        "freeze-attacks", "attack-submit", "evaluation-submit", "complete", "run-task", "reconcile", "self-test"))
    parser.add_argument("--block", choices=("all", "main", "access"), default="all")
    parser.add_argument("--results-dir", type=Path, default=OUT)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--package-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--tsp-id", type=int)
    args = parser.parse_args()
    result = self_test() if args.stage == "self-test" else operate(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
