"""Source, stage and wrapper receipts for the optional partner matrix."""
from __future__ import annotations
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .partner_data import SPEC, canonical, cells

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODULE = "experiments.optional20261118.partner_run"
SOURCE_NAMES = tuple(f"experiments/optional20261118/{name}" for name in (
    "partner_data.py", "partner_common.py", "partner_models.py", "partner_run.py", "partner_summary.py",
    "partner_checks.py", "partner_protocol.md")) + tuple(f"experiments/redesign20261118/{name}" for name in (
    "model.py", "inference.py", "sampling_diagnostics.py", "job.py"))
_CACHE = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    path = Path(path).resolve(); before = path.stat()
    key = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    if _CACHE.get(path, (None,))[0] == key:
        return _CACHE[path][1]
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require(key == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            f"Input changed while hashing: {path}")
    _CACHE[path] = key, value
    return value


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def absolute(path, base=ROOT):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def descriptor(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def verify_descriptor(row):
    path = absolute(row["path"])
    require(sha(path) == row["sha256"], f"Changed input bytes: {path}")
    return path


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def source_freeze():
    # Other independent optional tasks may have uncommitted files. Only the
    # declared dependency set must be exactly committed for this experiment.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    hashes = source_hashes()
    for name, expected in hashes.items():
        original = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)
        require(hashlib.sha256(original).hexdigest() == expected, f"Commit source before running: {name}")
    return commit, hashes


def final_main(path, *, full=True):
    path = absolute(path); value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("scope") == "complete_main_package"
            and value.get("final_main_package") is True, "A completed final MAIN package is required")
    require(not value.get("fixture", False) and isinstance(value.get("artifacts"), list) and value["artifacts"],
            "Missing/nonformal main artifact list")
    paths = [str(absolute(row["path"])) for row in value["artifacts"]]
    require(len(paths) == len(set(paths)), "Duplicate main artifact identity")
    if full:
        for row in value["artifacts"]:
            verify_descriptor(row)
    return descriptor(path)


def load_freeze(path):
    path = absolute(path); frozen = read(path)
    require(frozen.get("status") == "FROZEN" and frozen.get("scope") == "optional_partner_30"
            and not frozen.get("fixture", False), "Not a formal partner freeze")
    require(frozen["spec"] == SPEC and frozen["cells"] == cells(), "Frozen matrix/scientific settings changed")
    require(source_hashes() == frozen["source_sha256"], "Frozen partner dependency changed")
    verify_descriptor(frozen["main_receipt"])
    require(final_main(frozen["main_receipt"]["path"], full=False) == frozen["main_receipt"], "Changed main identity")
    require(Path(frozen["package"]).resolve() == path.parent, "Freeze was moved to another output package")
    return frozen


def cell_for(frozen, fit_id):
    selected = [cell for cell in frozen["cells"] if cell["id"] == fit_id]
    require(len(selected) == 1, "Fit identity absent from frozen 30-cell matrix")
    return selected[0]


def wrapper_guard(job_name, device):
    require(job_name, "Formal compute must run directly below the durable job.py wrapper")
    path = ROOT / "results/redesign20261118/jobs" / job_name / "receipt.json"
    value = read(path)
    require(value.get("name") == job_name and value.get("status") == "RUNNING"
            and value.get("pid") == os.getppid() and value.get("threads") == 2,
            "Compute stage is not the two-thread wrapper's direct child")
    expected = [sys.executable, *sys.orig_argv[1:]]
    command = value.get("command", [])
    require(command and Path(command[0]).resolve() == Path(expected[0]).resolve()
            and command[1:] == expected[1:], "Wrapper command differs from executing command")
    if device == "cuda":
        require(value.get("gpu") in ("0", "1", "slurm") and os.environ.get("CUDA_VISIBLE_DEVICES"),
                "GPU work requires one assigned GPU from the wrapper/scheduler")
        require("," not in os.environ["CUDA_VISIBLE_DEVICES"], "Exactly one visible GPU is required")
    else:
        require(device == "cpu" and value.get("gpu") == "cpu", "CPU task must use the dedicated CPU queue")
    identity = {key: value.get(key) for key in ("name", "pid", "hostname", "gpu", "threads", "command", "parent_commit", "cuda_visible_devices", "slurm_job_id")}
    return dict(path=str(path), identity=identity)


def verify_job(row):
    path = absolute(row["path"]); value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("exit_code") == 0,
            f"Outer job not successfully complete: {path}")
    require(all(value.get(key) == expected for key, expected in row["identity"].items()),
            f"Wrapper identity changed: {path}")
    return descriptor(path)


def output_hashes(folder):
    folder = Path(folder)
    return {str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name not in ("receipt.json", "receipt.json.tmp")}


def verify_receipt(path, frozen, stage, cell=None, *, jobs=True):
    path = Path(path); value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("stage") == stage
            and value.get("scope") == "optional_partner_30" and not value.get("fixture", False),
            f"Incomplete or foreign native receipt: {path}")
    require(value["freeze_sha256"] == sha(Path(frozen["package"]) / "freeze.json")
            and value["source_sha256"] == frozen["source_sha256"], "Native source/freeze identity mismatch")
    require(value.get("cell") == cell, "Native cell identity mismatch")
    require(value.get("output_sha256"), "Native receipt has no authenticated outputs")
    for name, expected in value["output_sha256"].items():
        p = Path(name)
        require(not p.is_absolute() and ".." not in p.parts, "Invalid relative output path")
        require(sha(path.parent / p) == expected, f"Changed native output: {p}")
    for row in value.get("inputs", []):
        verify_descriptor(row)
    if jobs:
        verify_job(value["job"])
    return value


def compute_stage(folder, frozen, stage, cell, job_name, device, inputs, body):
    folder = Path(folder)
    # No overwrite/resume is inferred for a failed, RUNNING, or partial attempt.
    if folder.exists():
        return verify_receipt(folder / "receipt.json", frozen, stage, cell)
    job = wrapper_guard(job_name, device)
    for row in inputs:
        verify_descriptor(row)
    folder.mkdir(parents=True, exist_ok=False)
    value = dict(status="RUNNING", scope="optional_partner_30", stage=stage, cell=cell,
                 freeze_sha256=sha(Path(frozen["package"]) / "freeze.json"),
                 source_sha256=frozen["source_sha256"], job=job, inputs=inputs, started_utc=utc())
    write(folder / "receipt.json", value); start = time.perf_counter()
    try:
        details = body(folder)
        require(source_hashes() == frozen["source_sha256"], "Source changed during compute stage")
        value.update(status="COMPLETED", ended_utc=utc(), seconds=time.perf_counter()-start,
                     details=details, output_sha256=output_hashes(folder))
    except BaseException as error:
        value.update(status="FAILED", ended_utc=utc(), seconds=time.perf_counter()-start,
                     error=repr(error), traceback=traceback.format_exc(), output_sha256=output_hashes(folder))
        write(folder / "receipt.json", value)
        raise
    write(folder / "receipt.json", value)
    return value


def stage_freeze(path, frozen, stage, members, extra):
    # Metadata stages run after native + outer completion and do not impersonate
    # compute jobs. Existing bytes are verified exactly; no partial acceptance.
    value = dict(status="FROZEN", scope="optional_partner_30", stage=stage,
                 freeze_sha256=sha(Path(frozen["package"]) / "freeze.json"),
                 source_sha256=frozen["source_sha256"], members=members, **extra)
    path = Path(path)
    if path.exists():
        require(read(path) == value, f"Existing metadata freeze differs: {path}")
    else:
        write(path, value)
    return value
