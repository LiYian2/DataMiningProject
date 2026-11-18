"""Administrative partner stage controller; immutable science remains in freeze.json.

A restart recovers existing checked_submit ledgers. Never restarts or overwrites a
failed compute identity. This process only submits, polls and reads metadata;
all native hashing/training/scoring/summary work is scheduled via two-thread jobs.
"""
from __future__ import annotations
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path.cwd()))

from experiments.optional20261118.partner_common import ROOT, MODULE, require, read, write, sha, utc, load_freeze
from experiments.optional20261118.partner_data import SPEC, cells
from experiments.redesign20261118.secondary_control import checked_submit

P = ROOT / "results/optional20261118/partner-v1"
C = ROOT / "results/optional20261118/partner-v1-control"
R = ROOT / "results/redesign20261118"
PYTHON = str(ROOT / ".venv/bin/python")
FREEZE = str(P / "freeze.json")
MAIN_SHA = "92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523"
PREFLIGHT_SHA = "3e4900919d4d60383fd2f791a4e038faab2b8ee02f743509121955894445edea"


def event(kind, **value):
    row = dict(utc=utc(), kind=kind, **value)
    with (C / "journal.jsonl").open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True)+"\n"); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps(row), flush=True)


def submit(stage, rows):
    for row in rows:
        path = C / "intents" / f"{row['name']}.json"
        intent = dict(stage=stage, **row)
        if path.exists(): require(read(path) == intent, "Existing intent belongs to another command")
        else: write(path, intent)
        ledger = checked_submit(row["name"], row["gpu"], row["command"])
        require(ledger["command"] == row["command"] and str(ledger["gpu"]) == str(row["gpu"]), "Wrong submission identity")
        row["ledger"] = ledger
    event("submitted_or_recovered", stage=stage, tasks=len(rows), ids=[row["ledger"]["tsp_id"] for row in rows])


def wait(stage, rows):
    previous = None
    while True:
        states = {}
        for row in rows:
            path = R / "jobs" / row["name"] / "receipt.json"
            if not path.exists():
                state = subprocess.check_output(["tsp", "-s", str(row["ledger"]["tsp_id"])],
                    env=dict(os.environ, TS_SOCKET=row["ledger"]["socket"]), text=True).strip()
                require(state != "finished", f"Finished task has no durable wrapper receipt: {row['name']}")
                states[row["name"]] = state.upper(); continue
            job = read(path)
            require(job["name"] == row["name"] and job["command"] == row["command"] and job["threads"] == 2
                    and str(job["gpu"]) == str(row["gpu"]), f"Changed job identity: {row['name']}")
            require(job.get("status") != "FAILED", f"Failed job preserved for diagnosis: {row['name']}")
            if job.get("status") == "COMPLETED":
                require(job.get("exit_code") == 0, f"Nonzero complete job: {row['name']}")
            states[row["name"]] = job.get("status", "UNKNOWN")
        counts = dict(collections.Counter(states.values()))
        write(C / "status.json", dict(status="RUNNING", stage=stage, counts=counts, tasks=states, observed_utc=utc()))
        if counts != previous: event("progress", stage=stage, counts=counts); previous = counts
        if all(state == "COMPLETED" for state in states.values()):
            event("outer_jobs_completed", stage=stage, tasks=len(rows)); return
        time.sleep(20)


def metadata_job(stage, name):
    command = [PYTHON, "-B", "-m", MODULE, stage, "--freeze", FREEZE]
    rows = [dict(name=name, gpu="cpu", command=command)]
    submit(stage, rows); wait(stage, rows)


def verify_native(stage, rows, frozen):
    folder = dict(fit="fits", calibrate="calibration", evaluate="evaluation").get(stage)
    for row in rows:
        cell = next(x for x in frozen["cells"] if x["id"] == row["fit_id"])
        value = read(P / folder / cell["id"] / "receipt.json")
        require(value["status"] == "COMPLETED" and value["stage"] == stage and value["cell"] == cell
                and value["freeze_sha256"] == sha(P / "freeze.json") and value["source_sha256"] == frozen["source_sha256"]
                and value["job"]["identity"]["name"] == row["name"], "Native completion/identity differs")
        # Native artifact bytes are checked by the following scheduled freeze or
        # summarize job, not by an unqueued CPU-intensive monitor.
    event("native_metadata_completed", stage=stage, tasks=len(rows))


def main():
    C.mkdir(parents=True, exist_ok=True); (C / "intents").mkdir(exist_ok=True)
    lock = (C / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    source = dict(path=str(Path(__file__).resolve()), sha256=sha(Path(__file__)), scope="administrative_submission_only")
    source_path = C / "controller_source.json"
    if source_path.exists(): require(read(source_path) == source, "Controller source changed; preserve old attempt")
    else: write(source_path, source)
    require(sha(ROOT / "results/redesign20261118/main-package-receipt.json") == MAIN_SHA, "Wrong completed main package")
    bootstrap = [dict(name="partner-freeze-v1", gpu="cpu", command=[PYTHON,"-B","-m",MODULE,"freeze","--main-receipt",
        str(ROOT / "results/redesign20261118/main-package-receipt.json"),"--out",str(P)])]
    submit("freeze", bootstrap); wait("freeze", bootstrap)
    frozen = load_freeze(FREEZE)
    preflight = ROOT / "experiments/optional20261118/partner_preflight.json"
    require(sha(preflight) == PREFLIGHT_SHA and frozen["source_sha256"] == read(preflight)["source_sha256"]
            and frozen["cells"] == cells() and frozen["spec"] == SPEC, "Source bytes or exact partner matrix differs")
    plan = read(P / "commands.json")
    require(plan["freeze_sha256"] == sha(P / "freeze.json") and len(plan["commands"]) == 91, "Wrong immutable command plan")
    for stage in ("fit", "calibrate", "evaluate"):
        tasks = []
        planned = [row for row in plan["commands"] if row["stage"] == stage]
        require(len(planned) == 30 and {row["fit_id"] for row in planned} == {row["id"] for row in cells()}, "Incomplete stage command set")
        for row in planned:
            name = f"{row['fit_id']}-{stage}-v1"
            command = [frozen["python"],"-B","-m",MODULE,stage,"--freeze",FREEZE,"--fit-id",row["fit_id"],"--device","cuda","--job-name",name]
            require(row["job_name"] == name and row["command"] == command and row["gpu_queue"] in (0,1), "Unrecognized stage command")
            tasks.append(dict(name=name, gpu=row["gpu_queue"], command=command, fit_id=row["fit_id"]))
        submit(stage,tasks); wait(stage,tasks); verify_native(stage,tasks,frozen)
        if stage == "fit": metadata_job("freeze-models", "partner-freeze-models-v1")
        elif stage == "calibrate": metadata_job("freeze-tests", "partner-freeze-tests-v1")
    row = next(row for row in plan["commands"] if row["stage"] == "summarize")
    expected = [frozen["python"],"-B","-m",MODULE,"summarize","--freeze",FREEZE,"--device","cpu","--job-name","partner-summary-v1"]
    require(row["command"] == expected and row["job_name"] == "partner-summary-v1", "Wrong summary command")
    tasks = [dict(name=row["job_name"],gpu="cpu",command=row["command"])]
    submit("summarize",tasks); wait("summarize",tasks)
    require(read(P / "summary/receipt.json")["status"] == "COMPLETED", "Summary native incomplete")
    metadata_job("complete", "partner-complete-v1")
    value = read(P / "package_receipt.json")
    require(value["status"] == "COMPLETED" and value["scope"] == "complete_optional_partner_package"
            and value["formal_neural_fits"] == 30 and value["total_optimizer_updates"] == 38400,
            "Final partner package differs")
    write(C / "status.json", dict(status="COMPLETED", observed_utc=utc(), package_receipt_sha256=sha(P / "package_receipt.json")))
    event("completed", package_receipt_sha256=sha(P / "package_receipt.json"))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        C.mkdir(parents=True, exist_ok=True)
        write(C / "failure.json", dict(status="FAILED", error=repr(error), traceback=traceback.format_exc(), utc=utc()))
        print(traceback.format_exc(), flush=True)
        raise
