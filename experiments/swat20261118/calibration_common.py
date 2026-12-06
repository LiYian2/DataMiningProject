"""Integrity and data contracts for six newly trained SWaT calibration fits."""
from __future__ import annotations
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODULE = "experiments.swat20261118.calibration_run"
SCOPE = "swat_independent_normal_calibration_6"
SEEDS = (2021, 3021, 4021)
RAW_SHA = "a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb"
CACHE_SHA = {
    "manifest.json": "9231d303f4fe61b965900a79c1d99e8a546ae3209a0cf6b77370ff6e844a3317",
    "features.npy": "e032d674daa9c15c76a59e1819b5d342ec4c802b7311bf2491ec311e88bd4475",
    "labels.npy": "58473d5d67df6f21649a0a9b182d790503bcface9ad265d6d033cd0a5c357e1e",
}
SPEC = dict(normal_points=495000, test_points=449919, channels=51,
    split_fraction=[.6, .2, .2], gap=2047,
    fit=[0, 297000], validation=[299047, 396000], calibration=[398047, 495000],
    test=[495000, 944919], seeds=list(SEEDS), profiles=["score", "label"],
    quantiles=[.99, .97], primary_quantile=.99, quantile_method="linear", comparison="strict_greater",
    scaler="official StandardScaler; fit segment only", windows="native complete nonoverlapping thre windows",
    test_common_prefix=448512, calibration_independent_of_fit_and_selection=True,
    checkpoint="official best normal validation MSE; last exact tie as released", draws=1,
    inference_rng="post-training -> calibration -> test, save before/after each pass",
    terminal="saved for audit only; no terminal evaluation or additional selection",
    numerical_fallback="stable [a,-a] only after preserved released FloatingPointError; no automatic retry",
    tail="unscored, never padded", reporting_clock=False,
    time_note="CSV date is an integer row index, not original timestamps; no verified attack IDs or hourly-rate claim")
_CACHE = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    path = Path(path).resolve(); before = path.stat()
    key = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    if _CACHE.get(path, (None,))[0] == key:
        return _CACHE[path][1]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require(key == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            f"Input changed while hashing: {path}")
    _CACHE[path] = key, digest
    return digest


def absolute(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def descriptor(path):
    path = absolute(path)
    return dict(path=str(path), sha256=sha(path))


def verify_descriptor(row):
    path = absolute(row["path"])
    require(sha(path) == row["sha256"], f"Changed input: {path}")
    return path


def cells():
    return [dict(id=f"calibration-{profile}-{seed}", profile=profile, seed=seed)
            for profile in ("score", "label") for seed in SEEDS]


def config_for(profile):
    require(profile in ("score", "label"), "Unknown released profile")
    tree = ast.parse((ROOT / "CATCH/ts_benchmark/baselines/catch/CATCH.py").read_text())
    defaults = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "DEFAULT_TRANSFORMER_BASED_HYPER_PARAMS" for t in node.targets))
    script = ROOT / f"CATCH/scripts/multivariate_detection/detect_{profile}/SWAT_script/CATCH.sh"
    tokens = shlex.split(script.read_text())
    overrides = json.loads(tokens[tokens.index("--model-hyper-params") + 1])
    return defaults | overrides | dict(freq="s", enc_in=51, dec_in=51, c_out=51,
        label_len=48, task_name="anomaly_detection", c_in=51)


def source_paths():
    names = [HERE / name for name in ("calibration_common.py", "calibration_run.py",
        "calibration_checks.py", "calibration_protocol.md")]
    names += [ROOT / name for name in ("experiments/redesign20261118/official.py",
        "experiments/redesign20261118/job.py", "experiments/swat/stable_mask.py",
        "CATCH/ts_benchmark/baselines/utils.py", "CATCH/ts_benchmark/utils/random_utils.py",
        "CATCH/ts_benchmark/utils/data_processing.py", "pyproject.toml", "uv.lock")]
    names += sorted((ROOT / "CATCH/ts_benchmark").rglob("*.py"))
    names += [ROOT / f"CATCH/scripts/multivariate_detection/detect_{p}/SWAT_script/CATCH.sh" for p in ("score", "label")]
    return sorted(set(names))


def source_hashes():
    return {str(path.relative_to(ROOT)): sha(path) for path in source_paths()}


def source_freeze():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    catch_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "CATCH", text=True).strip()
    # A source distribution vendors CATCH in the parent tree. An original
    # research checkout may instead provide it as a separate Git submodule.
    catch_prefix = subprocess.check_output(
        ["git", "rev-parse", "--show-prefix"], cwd=ROOT / "CATCH", text=True
    ).strip()
    hashes = source_hashes()
    for name, digest in hashes.items():
        if name.startswith("CATCH/") and not catch_prefix:
            repo, relative, revision = ROOT / "CATCH", name[6:], catch_commit
        else:
            repo, relative, revision = ROOT, name, commit
        raw = subprocess.check_output(["git", "show", f"{revision}:{relative}"], cwd=repo)
        require(hashlib.sha256(raw).hexdigest() == digest, f"Commit dependency before freezing: {name}")
    return dict(commit=commit, catch_commit=catch_commit, sha256=hashes)


def final_main(path, full=False):
    path = absolute(path); value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("scope") == "complete_main_package"
            and value.get("final_main_package") is True and value.get("artifacts") and not value.get("fixture"),
            "Requires the completed final MAIN package")
    require(len({str(absolute(x["path"])) for x in value["artifacts"]}) == len(value["artifacts"]), "Duplicate main artifacts")
    if full:
        for row in value["artifacts"]:
            verify_descriptor(row)
    return descriptor(path)


def verify_cache(cache, raw=False):
    cache = absolute(cache)
    for name, digest in CACHE_SHA.items():
        require(sha(cache / name) == digest, f"SWaT converted input changed: {name}")
    manifest = read(cache / "manifest.json")
    require(manifest["sha256"] == RAW_SHA and manifest["shape"] == [944919, 51]
            and len(manifest["columns"]) == 51, "Wrong SWaT data contract")
    if raw:
        require(sha(absolute(manifest["source"])) == RAW_SHA, "SWaT raw CSV changed")
    return manifest


def load_freeze(package):
    package = absolute(package); path = package / "freeze.json"; value = read(path)
    require(value.get("status") == "FROZEN" and value.get("scope") == SCOPE and not value.get("fixture"), "Foreign/nonformal freeze")
    require(value["spec"] == SPEC and value["cells"] == cells(), "Scientific matrix changed")
    require(value["source"]["sha256"] == source_hashes(), "Frozen source bytes changed")
    require(value["configs"] == {p: config_for(p) for p in ("score", "label")}, "Published configurations changed")
    require(Path(value["package"]).resolve() == package, "Package was moved")
    require(final_main(value["main_receipt"]["path"]) == value["main_receipt"], "Main package identity changed")
    verify_cache(value["cache"])
    verify_job(value["job"])
    return value


def cell_for(frozen, identity):
    found = [x for x in frozen["cells"] if x["id"] == identity]
    require(len(found) == 1, "Unknown identity")
    return found[0]


def wrapper_guard(job_name, device):
    require(job_name, "Formal stages require the durable job.py wrapper")
    path = ROOT / "results/redesign20261118/jobs" / job_name / "receipt.json"; value = read(path)
    require(value.get("status") == "RUNNING" and value.get("name") == job_name
            and value.get("pid") == os.getppid() and value.get("threads") == 2, "Not a two-thread wrapper direct child")
    expected = [sys.executable, *sys.orig_argv[1:]]; command = value.get("command", [])
    require(command and Path(command[0]).resolve() == Path(expected[0]).resolve()
            and command[1:] == expected[1:], "Wrapper command mismatch")
    if device == "cuda":
        require(value.get("gpu") in ("0", "1", "slurm") and os.environ.get("CUDA_VISIBLE_DEVICES")
                and "," not in os.environ["CUDA_VISIBLE_DEVICES"], "Require one assigned GPU")
    else:
        require(device == "cpu" and value.get("gpu") == "cpu", "CPU metadata must use the CPU queue")
    return dict(path=str(path), identity={k: value.get(k) for k in
        ("name", "pid", "hostname", "gpu", "threads", "command", "parent_commit", "cuda_visible_devices", "slurm_job_id")})


def verify_job(row):
    path = verify_descriptor(row) if "sha256" in row else absolute(row["path"])
    value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("exit_code") == 0, f"Wrapper not complete: {path}")
    require(all(value.get(k) == v for k, v in row.get("identity", {}).items()), "Wrapper identity changed")
    return descriptor(path)


def outputs(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(Path(folder).rglob("*"))
        if p.is_file() and p.name not in ("receipt.json", "receipt.json.tmp")}


def verify_receipt(path, frozen, stage, cell=None, jobs=True):
    path = Path(path); value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("scope") == SCOPE
            and value.get("stage") == stage and value.get("cell") == cell, f"Incomplete/foreign stage: {path}")
    require(value["freeze_sha256"] == sha(Path(frozen["package"]) / "freeze.json")
            and value["source_sha256"] == frozen["source"]["sha256"], "Stage source/freeze mismatch")
    require(value.get("output_sha256"), "Stage has no authenticated outputs")
    for rel, digest in value["output_sha256"].items():
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts, "Unsafe output path")
        require(sha(path.parent / rel) == digest, f"Stage output changed: {rel}")
    for row in value.get("inputs", []):
        verify_descriptor(row)
    if jobs:
        verify_job(value["job"])
    return value


def stage(folder, frozen, name, cell, job_name, device, inputs, body):
    folder = Path(folder)
    require(not folder.exists(), f"Preserve existing attempt; no overwrite: {folder}")
    job = wrapper_guard(job_name, device)
    for row in inputs:
        verify_descriptor(row)
    folder.mkdir(parents=True, exist_ok=False)
    value = dict(status="RUNNING", scope=SCOPE, stage=name, cell=cell, job=job,
        freeze_sha256=sha(Path(frozen["package"]) / "freeze.json"),
        source_sha256=frozen["source"]["sha256"], inputs=inputs, started_utc=utc())
    write(folder / "receipt.json", value); tick = time.perf_counter()
    try:
        details = body(folder)
        require(source_hashes() == frozen["source"]["sha256"], "Source changed during stage")
        verify_cache(frozen["cache"])
        value.update(status="COMPLETED", details=details)
    except BaseException as error:
        value.update(status="FAILED", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        value.update(ended_utc=utc(), seconds=time.perf_counter()-tick, output_sha256=outputs(folder))
        write(folder / "receipt.json", value)
    return value


def metadata(path, frozen, expected):
    path = Path(path); value = read(path)
    require(value.get("status") == "FROZEN" and value.get("scope") == SCOPE and value.get("stage") == expected,
            f"Missing/foreign prerequisite: {path}")
    require(value["freeze_sha256"] == sha(Path(frozen["package"]) / "freeze.json")
            and value["source_sha256"] == frozen["source"]["sha256"], "Prerequisite identity changed")
    require(len(value["cells"]) == 6 and {x["id"] for x in value["cells"]} == {x["id"] for x in cells()}, "Incomplete six-fit prerequisite")
    for row in value["members"]:
        verify_descriptor(row)
    verify_job(value["job"])
    return value
