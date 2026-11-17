"""Final-main-gated adapter for the three predeclared enhancement modules.

No producer or scientific rule is changed. Freeze/plan are metadata-only; run
invokes existing commands. GPU/CPU compute requires the existing job.py wrapper.
Assemble authenticates saved tables without loading models or prediction arrays.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from . import inference_control as io

ROOT, HERE, OUT = io.ROOT, io.HERE, io.OUT
SEEDS = (2021, 3021, 4021)
CHOICES = ("best", "terminal")
VARIANTS = ("none", "physical", "shuffled", "generic")
RECORDS = ("train3", "train4", "test1", "test2")
REPLICATES = (141111, 142222, 143333)
CONDITIONS = ("positive", "negative", "mixed")
ARMS = ("visible_fixed", "hidden_fixed")
PHASES = tuple(f"phase{a}_duration{d}" for a in (45, 180) for d in (32, 128))
FORMS = ("time", "frequency", "joint", "pair_joint")
BASELINES = ("band_ridge", "channel_power", "known_relation", "pooled_ridge")
OPERATIONS = (("point_q99", ""), *(("report", str(q)) for q in (.9, .95, .975, .99, .995)))
STAGES = ("physical-submit", "physical-select", "generic-submit", "physical-freeze",
          "formal-submit", "formal-audit", "prior-freeze", "prior-normal", "prior-calibrate",
          "prior-freeze-attacks", "prior-attack", "prior-evaluate-best", "prior-evaluate-terminal",
          "prior-summarize", "e-fit", "e-attack", "local-phase")
GPU_STAGES = {"prior-normal", "prior-attack", "local-phase"}
CPU_STAGES = {"prior-calibrate", "prior-evaluate-best", "prior-evaluate-terminal", "prior-summarize", "e-fit", "e-attack"}
SOURCE_NAMES = tuple(sorted(set(io.SOURCE_NAMES) | {
    "enhancement_control.py", "ENHANCEMENT_RUNBOOK.md", "physical.py", "prior_train.py",
    "secondary_control.py", "secondary_inference.py", "PHYSICAL_PROTOCOL.md", "SECONDARY_INFERENCE.md",
    "e_only_if.py", "E_ONLY_IF_PROTOCOL.md", "synthetic_replay.py", "SYNTHETIC_REPLAY.md"}))
read, write, sha, require = io.read, io.write, io.sha, io.require


def absolute(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def no_fixture(value):
    require(not value.get("fixture_only") and value.get("data_origin") != "synthetic_fixture"
            and not value.get("not_experiment_results"), "Fixture cannot enter an enhancement package")


class Products:
    def __init__(self):
        self.files = {}

    def add(self, path, expected=None):
        path = absolute(path)
        require(path.is_file(), f"Missing artifact: {path}")
        actual = sha(path)
        require(expected is None or actual == expected, f"Artifact changed: {path}")
        require(str(path) not in self.files or self.files[str(path)] == actual, "Conflicting artifact identities")
        self.files[str(path)] = actual
        return path

    def mapping(self, values):
        for path, digest in values.items():
            self.add(path, digest)

    def listed(self, rows, base=None):
        paths = []
        for row in rows:
            path = Path(row["path"])
            if base is not None:
                require(not path.is_absolute() and ".." not in path.parts, "Invalid relative product path")
                path = Path(base) / path
            paths.append(str(self.add(path, row["sha256"])))
        require(len(paths) == len(set(paths)), "Duplicate product path")
        return paths

    def outputs(self, receipt_path, value):
        require(value.get("status") == "COMPLETED", f"Incomplete receipt: {receipt_path}")
        no_fixture(value)
        self.add(receipt_path)
        for name, digest in value["output_sha256"].items():
            path = Path(name)
            require(not path.is_absolute() and ".." not in path.parts, "Invalid producer output path")
            self.add(Path(receipt_path).parent / path, digest)

    def rows(self):
        return [dict(path=path, sha256=digest) for path, digest in sorted(self.files.items())]


def final_gate(path, *, authenticate_artifacts=True, value=None):
    """Strict final semantics; optionally delegate member hashing to the producer.

    The fast mode is only used against an already authenticated frozen receipt
    SHA when the immediately invoked producer has its own full package barrier.
    """
    path = absolute(path)
    value = read(path) if value is None else value
    require(value.get("status") == "COMPLETED" and value.get("scope") == "complete_main_package"
            and value.get("final_main_package") is True, "Enhancements require the final complete main package")
    no_fixture(value)
    require(isinstance(value.get("artifacts"), list) and value["artifacts"], "Main artifact list is empty")
    if authenticate_artifacts:
        files = Products(); files.listed(value["artifacts"])
        artifacts = files.rows()
    else:
        artifacts = sorted([dict(path=str(absolute(row["path"])), sha256=row["sha256"]) for row in value["artifacts"]], key=lambda row: row["path"])
        require(len({row["path"] for row in artifacts}) == len(artifacts), "Duplicate product path")
    return dict(path=str(path), sha256=sha(path), artifacts=artifacts)


def descriptor(path):
    path = absolute(path)
    return dict(path=str(path), sha256=sha(path))


def sources():
    return {str(HERE / name): sha(HERE / name) for name in SOURCE_NAMES}


def source_freeze():
    paths = [str((HERE / name).relative_to(ROOT)) for name in SOURCE_NAMES]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    require(subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=ROOT).returncode == 0,
            "Commit the enhancement adapter and protocol before freezing")
    return sources()


def command(frozen, stage, candidate=None, choice=None):
    require(stage in STAGES, "Unknown enhancement stage")
    py = frozen["python"]; paths = frozen["paths"]
    base = [py, "-B", "-m"]
    if stage in STAGES[:6]:
        mapped = "freeze" if stage == "physical-freeze" else stage
        result = base + ["experiments.redesign20261118.secondary_control", mapped]
        if stage == "physical-submit":
            result += ["--main-package-receipt", frozen["main_package"]["path"]]
        return result
    if stage.startswith("prior-"):
        mapped = stage.removeprefix("prior-")
        if mapped.startswith("evaluate-"):
            mapped, choice = "evaluate", mapped.removeprefix("evaluate-")
        result = base + ["experiments.redesign20261118.secondary_inference", mapped, "--package-dir", paths["prior"]]
        if stage == "prior-freeze":
            result += ["--data-dir", paths["data"], "--main-package-receipt", frozen["main_package"]["path"]]
        if stage in {"prior-normal", "prior-attack"}:
            valid = {f"prior-{v}-{s}" for v in VARIANTS for s in SEEDS}
            require(candidate in valid and choice in CHOICES, "Worker needs a frozen candidate and checkpoint choice")
            require(stage != "prior-attack" or not candidate.startswith("prior-none-"), "No-prior attacks are reused, never re-inferred")
            result += ["--candidate", candidate, "--choice", choice, "--device", "cuda:0"]
        elif mapped == "evaluate":
            result += ["--choice", choice]
        return result
    if stage == "e-fit":
        return base + ["experiments.redesign20261118.e_only_if", "fit-normal", "--data-dir", paths["data"], "--out", paths["e_fit"], "--threads", "2"]
    if stage == "e-attack":
        return base + ["experiments.redesign20261118.e_only_if", "attack", "--data-dir", paths["data"], "--fit-dir", paths["e_fit"],
                       "--main-package-receipt", frozen["main_package"]["path"], "--out", paths["e_results"]]
    return [py, "-B", str(HERE / "synthetic_replay.py"), "--archive", paths["archive"], "--out", paths["phase"], "--include-local-phase"]


def freeze(main_receipt, package, archive=None):
    package = absolute(package)
    require(not package.exists(), "Enhancement package exists; preserve it")
    main = read(absolute(main_receipt)); gate = final_gate(main_receipt, value=main)
    members = {row["path"]: row["sha256"] for row in gate["artifacts"]}
    anchor = main["component_receipts"]["inference"]
    inference = absolute(anchor["path"])
    require(members.get(str(inference)) == anchor["sha256"], "Main inference component is not authenticated")
    main_freeze = inference.parent / "checkpoint_freeze.json"
    require(str(main_freeze) in members, "Main checkpoint freeze is not authenticated")
    primary = read(main_freeze); common = primary["common"]
    require(primary.get("block") == "all" and main["common"] == common, "Full main/access common settings required")
    # The existing E-only producer is deliberately frozen at the selected L256.
    require(common["length"] == 256, "Existing E-only protocol is L256; do not silently adapt another selection")
    data = absolute(primary["data_dir"])
    require(data == (OUT / "prepared-v2").resolve(), "Existing prior controller requires the prepared-v2 campaign path")
    require(sha(data / "manifest.json") == common["data_manifest_sha256"], "Prepared manifest differs from main")
    training_hosts = set()
    for name in members:
        path = Path(name)
        if path.name == "receipt.json" and path.parent.name.startswith("fit-") and path.parent.parent.name == "jobs":
            row = read(path)
            if row.get("status") == "COMPLETED" and row.get("gpu") in ("0", "1"):
                training_hosts.add(row["hostname"])
    require(training_hosts, "Main package has no authenticated allocated-container training host")
    archive = absolute(archive or OUT / "historical/synthetic-13911960")
    frozen = dict(status="FROZEN", schema_version=1, package_dir=str(package), main_package=gate,
        common=common, source_sha256=source_freeze(), source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=str(ROOT / ".venv/bin/python"), allocated_container_hosts=sorted(training_hosts),
        input_sha256={str(main_freeze): members[str(main_freeze)], str(data / "manifest.json"): sha(data / "manifest.json"),
                      str(archive / "manifest.json"): sha(archive / "manifest.json")},
        paths=dict(data=str(data), archive=str(archive), prior=str(package / "prior"), e_fit=str(package / "e-only-fit"),
                   e_results=str(package / "e-only-results"), phase=str(package / "local-phase-replay")),
        expected=dict(physical_pilots=8, pilot_updates=2000, new_prior_fits=9, reused_main_fits=3, choices=list(CHOICES),
                      e_only_seeds=list(SEEDS), phase_angles=[45, 180], phase_durations=[32, 128], phase_primary_neural_cells=72),
        scientific_selection_changed=False, predictions_or_labels_loaded=False)
    plan = []
    for stage in STAGES:
        if stage in {"prior-normal", "prior-attack"}:
            plan.append(dict(stage=stage, resource="one GPU; two threads", command_source="prior/worker_plan.json after prior-freeze; wrap each unique-checkpoint entry"))
        else:
            resource = "one GPU; two threads" if stage in GPU_STAGES else "CPU; two threads" if stage in CPU_STAGES else "metadata/submission"
            plan.append(dict(stage=stage, resource=resource, command=command(frozen, stage)))
    package.mkdir(parents=True)
    write(package / "commands.json", dict(stages=plan, submissions_made=False), once=True)
    frozen["commands_sha256"] = sha(package / "commands.json")
    write(package / "freeze.json", frozen, once=True)
    return frozen


def load_package(package, *, authenticate_main_artifacts=True):
    package = absolute(package); frozen = read(package / "freeze.json")
    require(frozen.get("status") == "FROZEN" and frozen["package_dir"] == str(package), "Invalid enhancement freeze")
    require(final_gate(frozen["main_package"]["path"], authenticate_artifacts=authenticate_main_artifacts) == frozen["main_package"], "Final main package changed")
    require(sources() == frozen["source_sha256"], "Enhancement source changed after freeze")
    io.check_hashes(frozen["input_sha256"])
    require(sha(package / "commands.json") == frozen["commands_sha256"], "Enhancement command plan changed")
    return frozen


def job_guard(frozen, stage, job_name):
    if stage not in GPU_STAGES | CPU_STAGES:
        if stage.endswith("submit"):
            require(socket.gethostname() in frozen["allocated_container_hosts"], "Submit only on the authenticated allocated container")
        return None
    require(job_name and Path(job_name).name == job_name, "Compute stages require --job-name from the existing job.py wrapper")
    path = OUT / "jobs" / job_name / "receipt.json"; job = read(path)
    require(job.get("status") == "RUNNING" and job.get("pid") == os.getppid() and job.get("hostname") == socket.gethostname()
            and job.get("threads") == 2, "Stage must be the direct child of its live two-thread job wrapper")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        require(os.environ.get(variable) == "2", "Two-thread wrapper environment required")
    require(job.get("cuda_visible_devices") == os.environ.get("CUDA_VISIBLE_DEVICES", ""), "GPU visibility differs from job receipt")
    if stage in GPU_STAGES:
        require(job.get("gpu") in ("0", "1", "slurm") and len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 1
                and os.environ.get("CUDA_VISIBLE_DEVICES"), "Exactly one wrapper-bound GPU required")
    if job.get("gpu") == "slurm":
        require(os.environ.get("SLURM_JOB_ID") == job.get("slurm_job_id") and os.environ.get("SLURMD_NODENAME") == socket.gethostname(),
                "Slurm compute-node allocation required")
    else:
        require(socket.gethostname() in frozen["allocated_container_hosts"], "Compute cannot run on a login or unregistered host")
    return {"path": str(path), "identity": {key: job.get(key) for key in ("name", "pid", "hostname", "gpu", "cuda_visible_devices", "slurm_job_id", "command", "threads", "parent_commit")}}


def stage_key(stage, candidate=None, choice=None):
    return f"{stage}-{candidate}-{choice}" if stage in {"prior-normal", "prior-attack"} else stage


def stage_outputs(frozen, stage, candidate=None, choice=None):
    paths = frozen["paths"]; prior = Path(paths["prior"]); selection = OUT / "secondary/selection"
    anchors = {"physical-submit": selection / "physical-submissions.json", "physical-select": selection / "physical.json",
        "generic-submit": selection / "generic-submissions.json", "physical-freeze": selection / "freeze.json",
        "formal-submit": selection / "formal-submissions.json", "formal-audit": selection / "formal-audit.json",
        "prior-freeze": prior / "checkpoint_freeze.json", "prior-calibrate": prior / "calibration_receipt.json",
        "prior-freeze-attacks": prior / "attack_freeze.json", "prior-evaluate-best": prior / "evaluation-receipt-best.json",
        "prior-evaluate-terminal": prior / "evaluation-receipt-terminal.json", "prior-summarize": prior / "summary/receipt.json",
        "e-fit": Path(paths["e_fit"]) / "normal_fit_manifest.json", "e-attack": Path(paths["e_results"]) / "evaluation_receipt.json",
        "local-phase": Path(paths["phase"]) / "manifest.json"}
    files = Products()
    if stage in {"prior-normal", "prior-attack"}:
        from . import secondary_inference as s
        value = read(prior / "checkpoint_freeze.json")
        require(value["main_package"] == frozen["main_package"], "Prior worker gate differs")
        row = s.candidate(prior, candidate, choice)
        files.mapping(s.worker_receipt(prior, value, row, stage.removeprefix("prior-")))
    else:
        anchor = files.add(anchors[stage]); value = read(anchor)
        if stage in {"e-fit", "e-attack", "local-phase", "prior-summarize"}:
            # Preserve every completed producer output, including raw tables/NPZs.
            for path in anchor.parent.rglob("*"):
                if path.is_file(): files.add(path)
            require(value.get("status") == "COMPLETED", "Producer did not complete")
        elif isinstance(value, dict) and "artifacts" in value:
            products = value["artifacts"]
            files.mapping(products) if isinstance(products, dict) else files.listed(products)
        if stage == "prior-freeze":
            files.add(prior / "worker_plan.json")
            for path, digest in value["catalog_sha256"].items(): files.add(path, digest)
    return files.files


def verified_run(package, frozen, stage, candidate=None, choice=None):
    path = absolute(package) / "runs" / stage_key(stage, candidate, choice) / "receipt.json"
    value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("exit_code") == 0 and value.get("stage") == stage,
            "Adapter command did not complete; preserve and diagnose its evidence")
    require(value["main_package_sha256"] == frozen["main_package"]["sha256"] and value["freeze_sha256"] == sha(absolute(package) / "freeze.json")
            and value["source_sha256"] == frozen["source_sha256"] and value["command"] == command(frozen, stage, candidate, choice),
            "Adapter execution belongs to another main package, source, or command")
    io.check_hashes(value["output_sha256"])
    return path, value


def run(package, stage, candidate=None, choice=None, job_name=None):
    package = absolute(package)
    folder = package / "runs" / stage_key(stage, candidate, choice)
    delegated = stage in STAGES[:6] or stage.startswith("prior-") or stage == "e-attack"
    frozen = load_package(package, authenticate_main_artifacts=folder.exists() or not delegated)
    argv = command(frozen, stage, candidate, choice)
    if folder.exists():
        return verified_run(package, frozen, stage, candidate, choice)[1]
    job_execution = job_guard(frozen, stage, job_name)
    if stage in {"prior-normal", "prior-attack"}:
        plan = read(Path(frozen["paths"]["prior"]) / "worker_plan.json")
        require(any(row["stage"] == stage.removeprefix("prior-") and row["id"] == candidate and row["checkpoint_choice"] == choice
                    for row in plan["jobs"]), "Worker is not a unique-checkpoint entry in the frozen plan")
    folder.mkdir(parents=True)
    receipt = dict(status="RUNNING", stage=stage, command=argv, started_utc=utc(), source_sha256=frozen["source_sha256"],
        main_package_sha256=frozen["main_package"]["sha256"], freeze_sha256=sha(package / "freeze.json"),
        job_execution=job_execution, hostname=socket.gethostname(), pid=os.getpid(), scientific_selection_changed=False,
        main_artifact_verification="existing producer package_barrier before work" if delegated else "adapter full artifact check before work")
    write(folder / "receipt.json", receipt); began = time.monotonic()
    try:
        with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
            result = subprocess.run(argv, cwd=ROOT, stdout=stdout, stderr=stderr, check=False)
        receipt["exit_code"] = result.returncode
        require(result.returncode == 0, f"Producer failed with exit {result.returncode}; preserve {folder}")
        receipt["output_sha256"] = stage_outputs(frozen, stage, candidate, choice)
        receipt.update(status="COMPLETED", ended_utc=utc(), seconds=time.monotonic()-began)
        write(folder / "receipt.json", receipt)
    except BaseException:
        receipt.update(status="FAILED", ended_utc=utc(), seconds=time.monotonic()-began, traceback=traceback.format_exc())
        write(folder / "receipt.json", receipt)
        raise
    return receipt


def table(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    require(rows, f"Empty summary table: {path}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def matrix(rows, keys, expected, label):
    actual = [tuple(str(row[key]) for key in keys) for row in rows]
    expected = {tuple(str(value) for value in key) for key in expected}
    require(len(actual) == len(expected) and set(actual) == expected, f"Missing/duplicate/unexpected {label} cell")


def event_matrix(rows, prefix, label):
    expected = {(s, r) for s in SEEDS for r in ("test1", "test2")}
    require(len(rows) == len(prefix)*len(SEEDS)*52, f"Incorrect {label} total event rows")
    for head in prefix:
        subset = [row for row in rows if all(str(row[k]) == str(v) for k, v in head.items())]
        counts = {}
        for row in subset:
            key = (int(row["seed"]), row["record"])
            counts.setdefault(key, []).append(row["attack_id"])
        require(set(counts) == expected, f"Incomplete {label} event groups")
        require(all(len(ids) == len(set(ids)) == (14 if record == "test1" else 38) for (_, record), ids in counts.items()),
                f"Missing/duplicate {label} events")


def physical_products(frozen, files):
    from . import secondary_inference as s
    folder = Path(frozen["paths"]["prior"])
    # The adapter already authenticated the exact main artifact list. Reapply
    # the producer metadata checks here without a second campaign.sha scan.
    prior = read(folder / "checkpoint_freeze.json")
    require(prior.get("status") == "FROZEN" and prior["package_dir"] == str(folder), "Invalid physical package freeze")
    s.grid(prior["fits"]); files.mapping(prior["source_sha256"]); files.mapping(prior["catalog_sha256"])
    require(prior["main_package"] == frozen["main_package"] and all(prior["common"].get(key) == value for key, value in frozen["common"].items()), "Prior belongs to another main package")
    s.attack_barrier(folder, prior)
    files.add(folder / "checkpoint_freeze.json"); files.mapping(prior["input_sha256"])
    files.mapping(s.normal_barrier(folder, prior)); files.mapping(s.attack_products(folder, prior))
    source = folder / "summary/receipt.json"; value = read(source)
    require(value.get("status") == "COMPLETED" and value.get("new_fits") == 9 and value.get("reused_no_prior_fits") == 3
            and value.get("choices") == list(CHOICES) and value.get("no_adverse_or_null_results_dropped") is True,
            "Physical summary is incomplete")
    require(value["checkpoint_freeze_sha256"] == sha(folder / "checkpoint_freeze.json") and value["main_package"] == frozen["main_package"]
            and value["source_sha256"] == prior["source_sha256"], "Physical summary identity differs")
    no_fixture(value); files.add(source); files.mapping(value["input_sha256"]); files.listed(value["artifacts"])
    for choice in CHOICES:
        wrapper = folder / f"evaluation-receipt-{choice}.json"; proof = read(files.add(wrapper))
        require(proof.get("status") == "COMPLETED" and proof["checkpoint_choice"] == choice
                and proof["attack_freeze_sha256"] == sha(folder / "attack_freeze.json"), "Prior evaluation wrapper differs")
        files.mapping(proof["artifacts"])
        native = read(folder / f"evaluation-{choice}/evaluation_receipt.json")
        require(native["catalog_sha256"] == sha(folder / f"catalog-{choice}.json")
                and native["calibration_sha256"] == sha(folder / f"calibration-{choice}.json")
                and native["data_manifest_sha256"] == frozen["common"]["data_manifest_sha256"]
                and native["freeze_sha256"] == sha(folder / f"evaluation-freeze-{choice}.json")
                and native["expected_events"] == 52 and native["expected_eligible_events"] == 13, "Prior evaluator identity differs")
        require(set(io.TABLES) <= set(native["table_sha256"]), "Prior evaluator table set is incomplete")
        for name, digest in native["table_sha256"].items():
            path = folder / f"evaluation-{choice}/{name}.csv"
            require(Path(name).name == name and proof["artifacts"].get(str(path)) == digest, "Prior native table is not bound to its wrapper")
            files.add(path, digest)
    owned = {str(absolute(item["path"])) for item in value["artifacts"]}
    required = ("point_metrics", "report_metrics", "offline_events", "normal_diagnostics", "edge_differences", "training_diagnostics",
                "point_contrasts", "point_contrast_summary", "event_metrics", "event_contrast_summary", "normal_pilots",
                "checkpoint_sensitivity", "checkpoint_sensitivity_summary", "normal_contrast_summary", "report_contrast_summary")
    tables = {}
    for name in required:
        path = folder / f"summary/{name}.csv"
        require(str(path) in owned, f"Physical summary artifact absent: {name}")
        tables[name] = table(path)
    matrix(tables["point_metrics"], ("checkpoint_choice", "variant", "seed", "record"),
        ((c, v, s, r) for c in CHOICES for v in VARIANTS for s in SEEDS for r in RECORDS), "physical point")
    matrix(tables["report_metrics"], ("checkpoint_choice", "variant", "seed", "record", "cadence", "threshold_kind", "quantile"),
        ((c, v, s, r, cadence, k, q) for c in CHOICES for v in VARIANTS for s in SEEDS for r in RECORDS
         for cadence in (128, 256) for k, q in OPERATIONS), "physical report")
    event_matrix(tables["offline_events"], [dict(checkpoint_choice=c, variant=v) for c in CHOICES for v in VARIANTS], "physical all52")
    matrix(tables["normal_diagnostics"], ("checkpoint_choice", "variant", "seed"),
        ((c, v, s) for c in CHOICES for v in VARIANTS for s in SEEDS), "physical normal")
    matrix(tables["normal_pilots"], ("variant", "strength"),
        [("none", 0), *(("physical", x) for x in (.00125, .005, .02)),
         *(("generic", x["strength"]) for x in prior["normal_pilot_selection"]["generic"]["candidates"])], "physical pilot")
    from .data import BASE_COLUMNS
    matrix(tables["edge_differences"], ("checkpoint_choice", "seed", "contrast", "query", "key"),
        ((c, seed, f"physical_minus_{v}", q, k) for c in CHOICES for seed in SEEDS for v in ("none", "shuffled", "generic")
         for q in BASE_COLUMNS for k in BASE_COLUMNS if q != k), "physical paired edge")
    matrix([row for row in tables["point_contrasts"] if row["metric"] == "ap"],
        ("checkpoint_choice", "seed", "record", "contrast"),
        ((c, seed, record, f"physical_minus_{v}") for c in CHOICES for seed in SEEDS for record in ("test1", "test2", "equal_record_mean")
         for v in ("none", "shuffled", "generic")), "physical AP contrast")
    return source, tables


def e_products(frozen, files):
    from . import e_only_if as e
    fit = Path(frozen["paths"]["e_fit"]); output = Path(frozen["paths"]["e_results"])
    fitted = e.validate_fit(frozen["paths"]["data"], fit)
    files.add(fit / "normal_fit_manifest.json"); files.listed(fitted["artifacts"], fit)
    matrix(fitted["candidates"], ("seed",), ((s,) for s in SEEDS), "E-only normal")
    source = files.add(output / "evaluation_receipt.json"); value = read(source)
    require(value.get("status") == "COMPLETED" and value["main_package"] == frozen["main_package"]
            and value["data_manifest_sha256"] == frozen["common"]["data_manifest_sha256"]
            and value["normal_fit_manifest_sha256"] == sha(fit / "normal_fit_manifest.json")
            and value["source_sha256"] == e.sources() and value["expected_events"] == 52
            and value["all_predictions_precede_label_load"] is True, "E-only evaluation identity differs")
    no_fixture(value)
    prediction_path = files.add(output / "prediction_manifest.json", value["prediction_manifest_sha256"])
    prediction = read(prediction_path)
    require(prediction["status"] == "COMPLETED" and prediction["labels_read"] is False and prediction["all_three_seeds_both_attack_records_saved"] is True
            and prediction["main_package"] == frozen["main_package"] and prediction["normal_fit_manifest_sha256"] == value["normal_fit_manifest_sha256"],
            "E-only prediction barrier differs")
    files.listed(prediction["products"], output)
    matrix(prediction["products"], ("seed", "record", "path"),
        ((s, r, f"{s}/{r}_evaluation_{m}.npz") for s in SEEDS for r in RECORDS for m in ("offline", "R128", "R256")), "E-only prediction")
    tables = {}
    require(set(value["table_sha256"]) == {"point_metrics", "point_events", "report_metrics", "report_events"}, "E-only table set differs")
    for name, digest in value["table_sha256"].items(): tables[name] = table(files.add(output / f"{name}.csv", digest))
    matrix(tables["point_metrics"], ("seed", "record"), ((s, r) for s in SEEDS for r in RECORDS), "E-only point")
    matrix(tables["report_metrics"], ("seed", "record", "cadence", "threshold_kind", "quantile"),
        ((s, r, cadence, k, q) for s in SEEDS for r in RECORDS for cadence in (128, 256) for k, q in OPERATIONS), "E-only report")
    event_matrix(tables["point_events"], [{}], "E-only native all52")
    event_matrix(tables["report_events"], [dict(cadence=c, threshold_kind=k, quantile=q) for c in (128, 256) for k, q in OPERATIONS], "E-only report all52")
    summary = read(files.add(output / "summary.json", value["summary_sha256"]))
    matrix(summary["equal_record_ap_by_seed"], ("seed",), ((s,) for s in SEEDS), "E-only AP summary")
    tables["ap_per_seed"] = summary["equal_record_ap_by_seed"]
    tables["ap_summary"] = [{k: summary[k] for k in ("mean", "sample_sd", "interpretation")}]
    return source, tables


def verified_job(package, frozen, files, stage, candidate=None, choice=None):
    run_path, executed = verified_run(package, frozen, stage, candidate, choice)
    files.add(run_path); files.mapping(executed["output_sha256"])
    require(executed.get("job_execution"), f"{stage} lacks a job-wrapper execution receipt")
    job_path = files.add(executed["job_execution"]["path"]); job = read(job_path)
    identity = executed["job_execution"]["identity"]
    expected = {"name", "pid", "hostname", "gpu", "cuda_visible_devices", "slurm_job_id", "command", "threads", "parent_commit"}
    require(set(identity) == expected and all(job.get(key) == value for key, value in identity.items()),
            f"{stage} job identity changed after execution")
    require(job.get("status") == "COMPLETED" and job.get("exit_code") == 0 and job.get("threads") == 2
            and job.get("hostname") == executed["hostname"], f"{stage} job did not complete")
    if stage in GPU_STAGES:
        require(job.get("gpu") in ("0", "1", "slurm") and job.get("cuda_visible_devices")
                and len(job["cuda_visible_devices"].split(",")) == 1, f"{stage} needs one GPU")
    return executed


def execution_products(package, frozen, files):
    """Command completion and outer wrapper completion are separate barriers."""
    for stage in STAGES:
        if stage in {"prior-normal", "prior-attack"}: continue
        if stage in GPU_STAGES | CPU_STAGES:
            verified_job(package, frozen, files, stage)
        else:
            path, executed = verified_run(package, frozen, stage)
            files.add(path); files.mapping(executed["output_sha256"])
    from . import secondary_inference as s
    folder = Path(frozen["paths"]["prior"])
    plan = read(files.add(folder / "worker_plan.json"))
    unique = s.unique_candidates(folder)
    expected = [(stage, row["id"], row["checkpoint_choice"]) for row in unique
                for stage in (("normal",) if row["variant"] == "none" else ("normal", "attack"))]
    matrix(plan["jobs"], ("stage", "id", "checkpoint_choice"), expected, "unique physical worker plan")
    for worker in plan["jobs"]:
        verified_job(package, frozen, files, "prior-" + worker["stage"], worker["id"], worker["checkpoint_choice"])


def phase_products(package, frozen, files):
    executed = verified_job(package, frozen, files, "local-phase")
    output = Path(frozen["paths"]["phase"]); source = output / "manifest.json"; value = read(source)
    files.outputs(source, value)
    require(value["new_fits"] == 0 and value["archived_fits"] == 18 and value["archived_updates_per_fit"] == 1280
            and value["cpu_only"] is False and value["local_phase_executed"] is True
            and value["historical_archive_manifest_sha256"] == sha(Path(frozen["paths"]["archive"]) / "manifest.json"), "Full historical replay plus phase block required")
    require(value["source_sha256"] == {name: sha(HERE / name) for name in ("synthetic_replay.py", "SYNTHETIC_REPLAY.md")}, "Phase producer source differs")
    gate = read(files.add(output / "replay_gate.json", value["output_sha256"]["replay_gate.json"]))
    require(gate["passed"] is True and gate["all_original_score_arrays_recomputed"] is True, "Historical neural replay gate failed")
    phase = output / "local_phase"; local = read(phase / "manifest.json"); files.outputs(phase / "manifest.json", local)
    required = {"metrics.csv", "summary.csv", "construction.csv", "data_prediction_sha256.json", "phase_sensitivity.png", "phase_sensitivity.pdf"}
    required |= {f"{kind}-{seed}-{condition}.npz" for kind in ("scores", "starts") for seed in REPLICATES for condition in CONDITIONS}
    require(required <= set(local["output_sha256"]), "Local phase output set is incomplete")
    require(local["angles"] == [45, 180] and local["durations"] == [32, 128] and local["new_fits"] == 0
            and local["normal_thresholds_reused"] is True and local["separate_from_historical_replay"] is True, "Phase protocol grid differs")
    require("local_phase/manifest.json" in value["output_sha256"] and str(source) in executed["output_sha256"], "Phase outputs are not bound to adapter execution")
    tables = {name: table(files.add(phase / f"{name}.csv", local["output_sha256"][f"{name}.csv"]))
              for name in ("metrics", "summary", "construction")}
    methods = [(arm, form) for arm in ARMS for form in FORMS] + [(method, "score") for method in BASELINES]
    matrix(tables["metrics"], ("replicate", "condition", "method", "form", "family"),
        ((s, c, m, f, p) for s in REPLICATES for c in CONDITIONS for m, f in methods for p in PHASES), "local phase")
    matrix(tables["summary"], ("condition", "method", "form", "family"),
        ((c, m, f, p) for c in CONDITIONS for m, f in methods for p in PHASES), "local phase summary")
    matrix(tables["construction"], ("replicate", "condition", "degrees", "duration"),
        ((s, c, a, d) for s in REPLICATES for c in CONDITIONS for a in (45, 180) for d in (32, 128)), "local phase construction")
    require(all(row["threshold_refit"] == "False" and int(row["examples"]) == 2048 for row in tables["metrics"]), "Phase thresholds or prevalence support differ")
    for row in tables["construction"]:
        require(int(row["start_seed"]) == 64000000 + int(row["replicate"]) + int(row["duration"]), "Phase placement seed differs")
        if row["degrees"] == "180" and row["duration"] == "128":
            require(math.isfinite(float(row["phase180_flip_max_difference"])) and float(row["phase180_flip_max_difference"]) <= 1e-5, "Phase180 equivalence failed")
    return source, tables


def assemble(package):
    package = absolute(package); frozen = load_package(package)
    anchor = package / "enhancement-package-receipt.json"
    if anchor.exists():
        value = read(anchor)
        require(value.get("status") == "COMPLETED" and value.get("scope") == "complete_enhancement_package"
                and value.get("final_enhancement_package") is True and value["main_package"] == frozen["main_package"]
                and value["freeze_sha256"] == sha(package / "freeze.json"), "Existing enhancement receipt differs")
        files = Products(); files.listed(value["artifacts"])
        return value
    output = package / "summary"; require(not output.exists(), "Partial enhancement summary exists; preserve it")
    files = Products(); files.add(package / "freeze.json"); files.add(package / "commands.json")
    files.add(frozen["main_package"]["path"], frozen["main_package"]["sha256"]); files.listed(frozen["main_package"]["artifacts"])
    files.mapping(frozen["source_sha256"]); files.mapping(frozen["input_sha256"])
    prior_receipt, priors = physical_products(frozen, files)
    e_receipt, extras = e_products(frozen, files)
    phase_receipt, phases = phase_products(package, frozen, files)
    execution_products(package, frozen, files)
    main = read(frozen["main_package"]["path"])
    comparison = main["component_receipts"]["comparison"]
    comparison_path = files.add(comparison["path"], comparison["sha256"])
    comparison_value = read(comparison_path)
    member = {str(absolute(row["path"])): row["sha256"] for row in comparison_value["artifacts"]}
    methods_path = comparison_path.parent / "methods_per_record.csv"
    require(str(methods_path) in member, "Main method comparison is not authenticated")
    methods = table(files.add(methods_path, member[str(methods_path)]))
    methods += [dict(row, method="iforest/E_only", kind="iforest", id=f"iforest-E_only-{row['seed']}",
                     timing_note="native contemporaneous E score; imposed report clock is separate") for row in extras["point_metrics"]]
    input_files = dict(files.files)
    output.mkdir()
    for prefix, tables in (("physical", priors), ("e_only", extras), ("local_phase", phases)):
        for name, rows in tables.items(): write_table(output / f"{prefix}_{name}.csv", rows)
    write_table(output / "methods_with_e_only_per_record.csv", methods)
    coverage = [dict(module="physical", new_neural_fits=9, reused_neural_fits=3, normal_pilot_fits=8,
        seed_record_checkpoint_cells=48, raw_point_rows=len(priors["point_metrics"]), main_package_sha256=frozen["main_package"]["sha256"]),
        dict(module="E_only_IF", new_neural_fits=0, cpu_fits=3, seed_record_cells=6, raw_point_rows=len(extras["point_metrics"])),
        dict(module="local_phase", new_neural_fits=0, reused_neural_fits=18, primary_neural_cells=72, raw_metric_rows=len(phases["metrics"]))]
    write_table(output / "module_coverage.csv", coverage)
    lines = ["# Predeclared enhancement results", "", f"Bound final main package SHA256: `{frozen['main_package']['sha256']}`.", "",
        "The physical block adds nine formal fits and eight normal-only pilots, reusing three B/frequency references. Best and terminal remain separate. E-only IF adds three CPU fits; the local phase block reuses eighteen archived checkpoints and their unchanged normal q95.", "",
        "The tables copy authenticated producer values. No new selection, inference, significance test, or outcome filtering occurs here. Three-seed sample SD describes variation. Native E-only timing and imposed release timing remain separate; these observations do not establish a causal effect.", "",
        "| Checkpoint | Physical AP contrast (equal-record) | Mean | Sample SD | Positive / zero / negative |", "|---|---|---:|---:|---:|"]
    for row in priors["point_contrast_summary"]:
        if row["record"] == "equal_record_mean" and row["metric"] == "ap":
            lines.append(f"| {row['checkpoint_choice']} | {row['contrast']} | {row['mean']} | {row['sample_sd']} | {row['positive']} / {row['zero']} / {row['negative']} |")
    e_ap = extras["ap_summary"][0]
    lines += ["", f"E-only IF equal-record AP mean: {e_ap['mean']}; sample SD: {e_ap['sample_sd']}. Every seed and both attack records are retained in the CSVs.", "",
        "| Phase family | Relation | Arm | All4 JOINT AP mean | Sample SD | Alarm fraction | Clean FPR |", "|---|---|---|---:|---:|---:|---:|"]
    for row in phases["summary"]:
        if row["method"] in ARMS and row["form"] == "joint":
            lines.append(f"| {row['family']} | {row['condition']} | {row['method']} | {row['ap_mean']} | {row['ap_sd']} | {row['alarm_fraction_mean']} | {row['clean_fpr_mean']} |")
    lines += ["", "The full phase tables also retain every scoring form, classical baseline, benign-control burden, perturbation boundary diagnostic, and paired placement seed. Local switching can change spectral magnitude; whole-window spectrum preservation is not claimed for the local panel."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    for path in output.iterdir(): files.add(path)
    value = dict(status="COMPLETED", scope="complete_enhancement_package", final_enhancement_package=True,
        main_package=frozen["main_package"], freeze_sha256=sha(package / "freeze.json"), source_sha256=frozen["source_sha256"],
        component_receipts={name: descriptor(path) for name, path in (("physical", prior_receipt), ("e_only_if", e_receipt), ("local_phase", phase_receipt))},
        main_formal_fit_identities=36, additional_formal_neural_fits=9, total_formal_fit_identities=45,
        additional_normal_pilots=8, additional_cpu_fits=3, synthetic_new_neural_fits=0,
        input_sha256=input_files, artifacts=files.rows(), no_adverse_or_null_results_dropped=True,
        new_statistics_or_selection=False, label_or_prediction_arrays_loaded=False)
    write(anchor, value, once=True)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    first = sub.add_parser("freeze"); first.add_argument("--main-package-receipt", required=True, type=Path)
    first.add_argument("--package-dir", required=True, type=Path); first.add_argument("--archive", type=Path)
    plan = sub.add_parser("plan"); plan.add_argument("--package-dir", required=True, type=Path)
    worker = sub.add_parser("run"); worker.add_argument("--package-dir", required=True, type=Path)
    worker.add_argument("--stage", required=True, choices=STAGES); worker.add_argument("--candidate")
    worker.add_argument("--choice", choices=CHOICES); worker.add_argument("--job-name")
    done = sub.add_parser("assemble"); done.add_argument("--package-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "freeze": result = freeze(args.main_package_receipt, args.package_dir, args.archive)
    elif args.action == "plan":
        load_package(args.package_dir); result = read(absolute(args.package_dir) / "commands.json")
    elif args.action == "run": result = run(args.package_dir, args.stage, args.candidate, args.choice, args.job_name)
    else: result = assemble(args.package_dir)
    print(json.dumps(result if args.action == "plan" else {"action": args.action, "status": result.get("status", "COMPLETED")}, indent=2))


if __name__ == "__main__":
    main()
