#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=catch-cost-formal
#SBATCH --array=0-9%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -euo pipefail
# Submit only after all30 fits are frozen. Root supplies --chdir to the shared
# worktree, --nodelist=gpu3-9, and distinct --output/--error paths using %A_%a.
# Argument: results/redesign20261118/inference/all/checkpoint_freeze.json
# Read-only local plan: bash this_file FREEZE --plan INDEX (0..9).
# Every task inherits Slurm CUDA visibility; never supply a physical CUDA index.
# Job and cost output directories must both be absent, including failed runs.
cost_bootstrap_python=python3
if [[ -x .venv/bin/python ]]; then
    cost_bootstrap_python=.venv/bin/python
fi
exec "$cost_bootstrap_python" - "$@" <<'PYTHON'
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def require(ok, message):
    if not ok:
        raise SystemExit("Cost matrix preflight: " + message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


parser = argparse.ArgumentParser(description="Frozen selected-best seed2021 cost matrix; no training")
parser.add_argument("freeze", type=Path)
parser.add_argument("--plan", type=int, metavar="INDEX", help="validate and print one task; no execution or output writes")
args = parser.parse_args()
root = Path.cwd().resolve()
require((root / "experiments/redesign20261118/cost.py").is_file(), "use the repository worktree as --chdir")
freeze_path = args.freeze.resolve()
frozen = read(freeze_path)
require(frozen.get("status") == "FROZEN" and frozen.get("block") == "all", "complete all30 checkpoint freeze required")
common = frozen["common"]
require(common["length"] in (256, 512, 2048) and common["draws"] in (8, 16), "invalid frozen length/draw count")
require(common["updates"] in (2000, 4000, 8000), "invalid frozen formal update budget")
expected_ids = {f"main-{view}-{mask}-{seed}" for seed in (2021, 3021, 4021)
                for view in ("B", "controller", "copy") for mask in ("frequency", "shared")}
expected_ids |= {f"access-{view}-{access}-{seed}" for seed in (2021, 3021, 4021)
                 for view in ("controller", "copy") for access in ("visible", "hidden")}
fits = frozen["fits"]
require(len(fits) == 30 and {row["id"] for row in fits} == expected_ids, "formal30 identities are incomplete or duplicated")
selected = sorted((row for row in fits if row["seed"] == 2021), key=lambda row: row["id"])
require(len(selected) == 10 and {row["id"] for row in selected} ==
        {name for name in expected_ids if name.endswith("-2021")}, "exactly ten seed2021 method identities required")
if args.plan is None:
    require(os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_ARRAY_JOB_ID"), "allocated Slurm array required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Slurm GPU visibility is missing; do not set a CUDA index manually")
    require(os.environ.get("SLURM_CPUS_PER_TASK") == "2", "exactly two allocated CPU threads required")
    index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
else:
    index = args.plan
require(0 <= index < 10, "array index must be0..9")
cell = selected[index]
family = cell["family"]
suffix = cell["mask"] if family == "main" else cell["access"]
require(cell["id"] == f"{family}-{cell['input']}-{suffix}-2021", "selected cell identity differs")
require((family == "main" and cell["access"] == "ordinary") or
        (family == "access" and cell["mask"] == "frequency"), "invalid selected method family")

commit = frozen["source_commit"]
require(re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "source_commit must be a complete Git SHA")
source_name = "experiments/redesign20261118/cost.py"
committed = subprocess.run(["git", "show", f"{commit}:{source_name}"], cwd=root, capture_output=True, check=False)
require(committed.returncode == 0, "cost.py is absent from the frozen source commit")
cost_sha = sha(root / source_name)
require(cost_sha == hashlib.sha256(committed.stdout).hexdigest(), "cost.py differs from frozen source_commit")
guards = {str(Path(path).resolve()): digest for path, digest in frozen["input_sha256"].items()}
source_guards = {str(Path(path).resolve()): digest for path, digest in frozen["source_sha256"].items()}
job_source = root / "experiments/redesign20261118/job.py"
require(source_guards.get(str(job_source)) == sha(job_source), "job.py differs from frozen execution source")


def checked(path):
    path = Path(path).resolve()
    require(str(path) in guards and sha(path) == guards[str(path)], "normal fit/data artifact absent or changed: " + str(path))
    return path


folder = Path(cell["fit_dir"]).resolve()
fit = read(checked(folder / "fit.json"))
status = read(checked(folder / "status.json"))
require(status.get("status") == "COMPLETED" and status.get("updates") == common["updates"], "selected formal fit is incomplete")
require(fit.get("normal_only") is True and fit.get("attack_arrays_read") is False, "selected fit is not normal-only")
require(("main" if fit["family"] == "mask" else fit["family"]) == family and
        all(fit[key] == cell[key] for key in ("input", "mask", "access", "seed")), "selected fit metadata identity differs")
require(fit["length"] == common["length"] and fit["updates"] == common["updates"] and
        fit["contract"]["data_manifest_sha256"] == common["data_manifest_sha256"], "selected fit common contract differs")
best = cell["checkpoints"]["best"]
require(best["update"] == fit["best_update"] and best["checkpoint_sha256"] == fit["best_checkpoint_sha256"], "normal-selected checkpoint identity differs")
require(fit["best_checkpoint"] == f"checkpoint_{fit['best_update']:06d}.pt", "invalid selected checkpoint filename")
checkpoint = checked(best["path"])
require(checkpoint == (folder / fit["best_checkpoint"]).resolve() and sha(checkpoint) == best["checkpoint_sha256"], "selected checkpoint bytes or path changed")
data = Path(frozen["data_dir"]).resolve()
require(sha(checked(data / "manifest.json")) == common["data_manifest_sha256"], "prepared manifest differs")

name = f"cost-formal-{cell['id']}-v1"
output = Path(frozen["results_dir"]).resolve() / name
job_directory = root / "results/redesign20261118/jobs" / name
for path in (output, job_directory):
    require(not os.path.lexists(path), "preserve existing output/receipt; choose a new reviewed attempt: " + str(path))
python = root / ".venv/bin/python"
command = [str(python), "-m", "experiments.redesign20261118.job", "--name", name,
           "--gpu", "slurm", "--threads", "2", "--", str(python), "-m", "experiments.redesign20261118.cost",
           "--data-dir", str(data), "--checkpoint", str(checkpoint), "--out", str(output),
           "--draws", str(common["draws"]), "--threads", "2", "--model-batch-size", "32",
           "--measurements", "50", "--warmups", "5", "--components", "time",
           "--input-stage", "raw", "--cadence", str(common["length"])]
print(json.dumps(dict(status="PLAN_ONLY" if args.plan is not None else "READY", array_index=index,
    sorted_seed2021_ids=[row["id"] for row in selected], fit_id=cell["id"], checkpoint_choice="best",
    checkpoint_sha256=best["checkpoint_sha256"], checkpoint_freeze=str(freeze_path), freeze_sha256=sha(freeze_path),
    source_commit=commit, cost_source_sha256=cost_sha, length=common["length"], draws=common["draws"],
    physical_window_batch_size=1, normal_only=True, model_loaded_by_preflight=False,
    slurm_array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"), cuda_visibility_inherited=True,
    output=str(output), job_directory=str(job_directory), command=command)), flush=True)
if args.plan is None:
    require(python.is_file() and os.access(python, os.X_OK), "shared .venv Python is missing")
    os.execv(str(python), command)
PYTHON
