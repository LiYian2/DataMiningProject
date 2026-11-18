"""Fixed independent-audit successor; leaves the running producer untouched."""
from __future__ import annotations
import argparse
import fcntl
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

from . import bridge_core as core
from .bridge_control import inspect_jobs
from experiments.redesign20261118 import campaign
from experiments.redesign20261118.secondary_control import checked_submit

AUDIT_COMMIT = "d53c43b360369da10c1de020b86328df67512e62"
AUDIT_PATHS = ["experiments/swat20261118/" + name for name in ("audit.py","audit_checks.py","audit_PROTOCOL.md")]


def verify_auditor():
    import hashlib
    result = {}
    for relative in AUDIT_PATHS:
        original = subprocess.check_output(["git","-C",str(core.ROOT),"show",f"{AUDIT_COMMIT}:{relative}"])
        expected = hashlib.sha256(original).hexdigest()
        core.require(core.sha(core.ROOT / relative) == expected, "independent auditor differs from its frozen commit")
        result[relative] = expected
    return result


def run(args):
    package = args.package_dir.resolve()
    out = args.control_dir.resolve()
    core.require(not out.is_relative_to(package), "audit waiter state must stay outside the producer archive snapshot")
    out.mkdir(parents=True,exist_ok=True)
    status_path = out / "status.json"
    core.require(not status_path.exists(), "preserve existing audit waiter; no automatic retry or duplicate launch")
    source = verify_auditor()
    command = [sys.executable,"-m","experiments.swat20261118.audit","bridge","--package-dir",str(package),
               "--out",str(package / "independent-audit"),"--job-name",args.job_name,"--threads","2"]
    state = dict(status="RUNNING",stage="waiting_for_producer",pid=os.getpid(),started_utc=core.now(),
                 package=str(package),job_name=args.job_name,command=command,auditor_commit=AUDIT_COMMIT,
                 auditor_source_sha256=source,controller_sha256=core.sha(__file__),
                 new_fit_or_inference=False,queue_capacity_mutations=False)
    def update(stage):
        state.update(stage=stage,observed_utc=core.now())
        core.write(status_path,state,exclusive=False)
        with (out / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(state,allow_nan=False)+"\n")
        print(json.dumps(dict(status=state["status"],stage=stage,job_name=args.job_name)),flush=True)
    update("waiting_for_producer")
    try:
        while True:
            producer = core.read(package / "controller_status.json")
            core.require(producer["status"] != "FAILED", "bridge producer failed; independent audit must not start")
            if producer["status"] == "COMPLETED" and (package / "small_artifacts.json").exists():
                receipt = core.read(package / "summary/receipt.json")
                core.require(receipt["status"] == "COMPLETED" and receipt["identities"] == 12, "native summary incomplete")
                parent = core.read(receipt["parent_job"]["receipt_path"])
                core.require(parent["status"] == "COMPLETED" and parent["exit_code"] == 0, "summary outer job incomplete")
                state["producer_summary"] = core.artifact(package / "summary/receipt.json")
                state["producer_summary_outer"] = core.artifact(receipt["parent_job"]["receipt_path"])
                break
            time.sleep(60)
        core.require(source == verify_auditor(), "independent auditor changed during producer wait")
        submission = checked_submit(args.job_name,"cpu",command)
        state["submission"] = core.artifact(campaign.OUT / "submissions" / f"{args.job_name}.json")
        update("independent_audit_submitted")
        while inspect_jobs([args.job_name])[args.job_name] != "COMPLETED":
            time.sleep(60)
        path = package / "independent-audit/receipt.json"
        receipt = core.read(path)
        core.require(receipt["status"] == "COMPLETED" and receipt["scope"] == "swat_independent_numeric_audit"
                     and receipt["module"] == "bridge" and receipt["independent_arithmetic_passed"] is True,
                     "independent native audit is incomplete")
        core.require(receipt["source_sha256"] == source and receipt["summary_receipt_sha256"] == state["producer_summary"]["sha256"],
                     "independent audit source or producer binding differs")
        core.require(receipt["counts"] == dict(identities=12,new_fits=9,reused_originals=3,new_thresholds_verified=9,full_label_runs=35),
                     "independent audit did not verify the full declared scope")
        for name,digest in receipt["output_sha256"].items():
            core.require(core.sha(path.parent / name) == digest,"independent audit output changed")
        jobdir = campaign.OUT / "jobs" / args.job_name
        files = [core.artifact(p) for p in sorted(path.parent.iterdir()) if p.is_file()]
        files += [core.artifact(p) for p in sorted(jobdir.iterdir()) if p.is_file()]
        files.append(state["submission"])
        state.update(status="COMPLETED",receipt=core.artifact(path),outer=core.artifact(jobdir / "receipt.json"),
                     counts=receipt["counts"],files=files,ended_utc=core.now())
        update("independent_audit_completed")
    except BaseException:
        state.update(status="FAILED",traceback=traceback.format_exc(),failed_utc=core.now())
        update("stopped_on_failure")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir",type=Path,required=True)
    parser.add_argument("--control-dir",type=Path,required=True)
    parser.add_argument("--job-name",default="swat-bridge-independent-audit-v2")
    args = parser.parse_args()
    args.control_dir.mkdir(parents=True,exist_ok=True)
    with (args.control_dir / "lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__=="__main__":
    main()
