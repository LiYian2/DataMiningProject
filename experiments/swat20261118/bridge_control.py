"""Wait for the nine already-submitted fits, then finish the frozen bridge block.

This controller never submits fits, changes queue capacity, retries a failed
payload or changes a scientific setting. It uses the existing checked_submit
ledger and submits only checkpoint-freeze, nine evaluations and summary.
"""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import os
import sys
import time
import traceback

from . import bridge_core as core
from experiments.redesign20261118 import campaign
from experiments.redesign20261118.secondary_control import checked_submit


def validate_submission(name, command, gpu=None):
    path = campaign.OUT / "submissions" / f"{name}.json"
    value = core.read(path)
    core.require(value["name"] == name and value["command"] == command, "submission does not match the frozen payload")
    if gpu is not None:
        core.require(str(value["gpu"]) == str(gpu), "existing submission belongs to another physical card")
    return value


def inspect_jobs(names):
    rows = {}
    for name in names:
        path = campaign.OUT / "jobs" / name / "receipt.json"
        row = core.read(path) if path.exists() else {}
        state = row.get("status", "QUEUED")
        if state == "FAILED" or (state == "COMPLETED" and row.get("exit_code") != 0):
            raise RuntimeError(f"predecessor failed; preserve it and stop dependent stages: {path}")
        if state == "COMPLETED":
            submission = core.read(campaign.OUT / "submissions" / f"{name}.json")
            core.require(row["command"] == submission["command"] and row["name"] == name and row["threads"] == 2,
                         "completed job identity or thread contract differs")
        rows[name] = state
    return rows


def small_manifest(package, names):
    result = []
    def add(path, relative):
        result.append(dict(archive_path=relative, **core.artifact(path)))
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".csv", ".md", ".py", ".log"):
            if path.name not in ("small_artifacts.json", "archive_failure.json"):
                add(path, "package/" + str(path.relative_to(package)))
    for name in sorted(set(names)):
        submission = campaign.OUT / "submissions" / f"{name}.json"
        add(submission, f"submissions/{name}.json")
        folder = campaign.OUT / "jobs" / name
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in (".json", ".log"):
                add(path, f"jobs/{name}/{path.name}")
    plan = core.read(package / "plan.json")
    for relative, expected in plan["sources"].items():
        path = core.ROOT / relative
        core.require(core.sha(path) == expected, "training source changed before archival")
        add(path, "sources/" + relative)
    for path in (Path(__file__).resolve(), Path(__file__).with_name("bridge.py"),
                 Path(__file__).with_name("bridge_checks.py"), Path(__file__).with_name("bridge_evaluation_checks.py")):
        add(path, "sources/" + str(path.relative_to(core.ROOT)))
    core.require(len({r["archive_path"] for r in result}) == len(result), "duplicate archive destination")
    manifest = dict(status="COMPLETED", scope="bridge_original_small_artifacts", package=str(package),
                    files=result, large_arrays_and_checkpoints_remain_remote=True,
                    bytes=sum(r["bytes"] for r in result), created_utc=core.now())
    core.write(package / "small_artifacts.json", manifest)
    return core.artifact(package / "small_artifacts.json")


def run(args):
    package = args.package_dir.resolve()
    plan = core.validate_plan(package / "plan.json", data=False)
    core.require(str(package) == plan["out"] and package.name == f"bridge-{args.tag}", "package/tag identity differs")
    core.require(args.interval >= 30, "poll interval must be at least30seconds")
    parent_plan_job = args.plan_job_name or f"swat-bridge-freeze-{args.tag}"
    parent_receipt = core.read(campaign.OUT / "jobs" / parent_plan_job / "receipt.json")
    core.require(parent_receipt.get("status") == "COMPLETED" and parent_receipt.get("exit_code") == 0,
                 "initial plan outer job has not completed")
    task_bundle = core.read(package / "fit_commands.json")
    core.verify_artifact(task_bundle["plan"])
    tasks = task_bundle["tasks"]
    expected = {r["id"] for r in core.identities() if not r["reused"]}
    core.require(len(tasks) == 9 and {r["id"] for r in tasks} == expected, "fixed nine fit commands missing")
    fit_names = []
    for task in tasks:
        name = f"swat-bridge-{task['id']}-{args.tag}"
        validate_submission(name, task["command"])
        fit_names.append(name)
    owned_status = package / "controller_status.json"
    source_sha = core.sha(__file__)
    if owned_status.exists():
        prior = core.read(owned_status)
        core.require(prior["controller_sha256"] == source_sha, "controller source changed during an active package")
        core.require(prior["status"] != "FAILED", "preserve failed controller; inspect before any explicit recovery")
        if prior["status"] == "COMPLETED":
            core.verify_artifact(prior["summary"])
            return
    names = [parent_plan_job, *fit_names]
    state = dict(status="RUNNING", stage="wait_all_nine_fits", package=str(package),
                 controller_pid=os.getpid(), controller_sha256=source_sha,
                 started_utc=core.now(), plan=core.artifact(package / "plan.json"),
                 fits_submitted_by_this_controller=False, queue_capacity_mutations=False)
    def update(stage, rows=None):
        state.update(stage=stage, observed_utc=core.now())
        if rows is not None:
            state["counts"] = dict(Counter(rows.values()))
        core.write(owned_status,state,exclusive=False)
        with (package / "controller_events.jsonl").open("a") as f:
            f.write(json.dumps(state,allow_nan=False)+"\n")
        print(json.dumps(dict(status=state["status"],stage=stage,counts=state.get("counts"))),flush=True)
    def wait_all(stage, selected_names, native_fits=False):
        previous = None
        while True:
            rows = inspect_jobs(selected_names)
            if native_fits:
                for task in tasks:
                    path = package / "fits" / task["id"] / "status.json"
                    if path.exists() and core.read(path).get("status") == "FAILED":
                        raise RuntimeError(f"native bridge fit failed: {path}")
            if rows != previous:
                update(stage,rows)
                previous = rows
            if all(v == "COMPLETED" for v in rows.values()):
                return
            time.sleep(args.interval)
    try:
        wait_all("wait_all_nine_fits",fit_names,native_fits=True)
        name = f"swat-bridge-checkpoints-{args.tag}"
        command = [sys.executable,"-m","experiments.swat20261118.bridge","freeze-checkpoints",
                   "--plan",str(package / "plan.json"),"--job-name",name]
        checked_submit(name,"cpu",command)
        names.append(name)
        wait_all("checkpoint_freeze",[name])
        frozen = core.artifact(package / "checkpoint_freeze.json")
        bundle = core.read(package / "evaluation_commands.json")
        core.require(bundle["checkpoint_freeze"] == frozen and len(bundle["tasks"]) == 9
                     and {t["id"] for t in bundle["tasks"]} == expected,
                     "evaluation command manifest does not match the twelve-checkpoint freeze")
        evaluation_names = []
        for index,task in enumerate(bundle["tasks"]):
            name = f"swat-bridge-eval-{task['id']}-{args.tag}"
            checked_submit(name,index%2,task["command"])
            evaluation_names.append(name)
            names.append(name)
        wait_all("native_label_evaluations",evaluation_names)
        name = f"swat-bridge-summary-{args.tag}"
        command = [sys.executable,"-m","experiments.swat20261118.bridge","summarize",
                   "--freeze",str(package / "checkpoint_freeze.json"),"--job-name",name]
        checked_submit(name,"cpu",command)
        names.append(name)
        wait_all("summary",[name])
        summary = core.read(package / "summary/receipt.json")
        core.require(summary["status"] == "COMPLETED" and summary["identities"] == 12
                     and summary["new_evaluations"] == 9, "completed summary scope differs")
        state.update(status="COMPLETED", summary=core.artifact(package / "summary/receipt.json"),
                     owned_jobs=names, ended_utc=core.now())
        update("completed")
    except BaseException:
        state.update(status="FAILED",traceback=traceback.format_exc(),failed_utc=core.now(),owned_jobs=names)
        update("stopped_on_failure")
        raise
    try:
        result = small_manifest(package,names)
        print(json.dumps(dict(status="COMPLETED",summary=state["summary"],small_manifest=result)),flush=True)
    except BaseException:
        core.write(package / "archive_failure.json",dict(status="FAILED",summary_completed=True,
                   traceback=traceback.format_exc(),utc=core.now()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir",type=Path,required=True)
    parser.add_argument("--tag",default="v2")
    parser.add_argument("--plan-job-name")
    parser.add_argument("--interval",type=int,default=60)
    args = parser.parse_args()
    lock = args.package_dir.resolve() / "controller.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
