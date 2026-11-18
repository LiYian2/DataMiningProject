"""Close the SWaT wrapper-resource ledger; never submit or mutate tsp jobs."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WRAPPERS = ROOT / "results/redesign20261118"
OUT = ROOT / "results/swat20261118"
# Exactly one reviewed pre-start administrative cancellation. New exceptions
# require new evidence and a reviewed source change; absence alone is never proof.
CANCELLED_SHA = "35bdc70631f947e20106d80c0952c4c21e3c9401a9e40a4221e8276c4f04c2f6"
CANCELLED_NAME = "swat-calibration-label-4021-fit-v1"
SOCKETS = {key: f"/tmp/catch-redesign-20261118-{key}.sock" for key in ("cpu", "gpu0", "gpu1")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def descriptor(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def bound(item):
    path = Path(item.get("path", item.get("receipt_path"))).resolve()
    if "sha256" in item:
        require(sha(path) == item["sha256"], f"Bound receipt changed: {path}")
    return path


def check_outputs(value, folder):
    # Recheck small audit/summary outputs. Scientific bulk manifests remain bound
    # through their completed receipts; this is not another neural-result audit.
    outputs = value.get("output_sha256", value.get("artifacts"))
    require(bool(outputs), f"Missing summary/audit outputs: {folder}")
    if isinstance(outputs, dict):
        for name, digest in outputs.items():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe relative output")
            require(sha(folder / name) == digest, f"Output changed: {folder/name}")
    else:
        for item in outputs:
            bound(item)


def complete_outer(item, module, stage):
    path = bound(item)
    value = read(path)
    require(value.get("status") == "COMPLETED" and value.get("exit_code") == 0 and value.get("threads") == 2,
            f"Critical outer job is incomplete: {path}")
    require(all(value.get(k) == v for k, v in item.get("identity", {}).items()), "Outer identity changed")
    command = value.get("command", [])
    expected = ["-m", "experiments.swat20261118."+module] + ([stage] if stage else [])
    require(sum(command[i:i+len(expected)] == expected for i in range(len(command))) == 1,
            "Critical outer command belongs to another stage")
    if "name" in item:
        require(value["name"] == item["name"], "Outer name mismatch")
    return value["name"], descriptor(path)


def completed_packages(paths):
    """The actual final producers are calibration/package and bridge/summary."""
    require(len(paths) == 4 and len({Path(p).resolve() for p in paths}) == 4, "Supply four distinct final receipts")
    roles = {}; bodies = {}; required_jobs = {}
    for path in paths:
        path = Path(path).resolve(); value = read(path)
        require(value.get("status") == "COMPLETED" and not value.get("fixture", False), f"Unfinished/nonformal receipt: {path}")
        scope = value.get("scope")
        if scope == "complete_swat_independent_calibration_package":
            role = "calibration_package"
            require(value.get("final_calibration_package") is True and value.get("formal_fits") == 6, "Wrong calibration package scope")
            expected = {f"calibration-{p}-{s}" for p in ("score", "label") for s in (2021, 3021, 4021)}
            require(len(value["cells"]) == 6 and {c["id"] for c in value["cells"]} == expected, "Incomplete six-fit package")
            freeze = read(bound(value["producer_freeze"]))
            require(freeze.get("version", 1) in (1,2), "Unsupported calibration package version")
            item = value["complete_job"]
            command_identity = ("calibration_v2_summary" if freeze.get("version") == 2 else "calibration_summary", "complete")
        elif scope == "swat_label_implementation_bridge":
            role = "bridge_summary"
            require((value.get("identities"), value.get("new_fits"), value.get("reused_released_label"), value.get("new_evaluations")) == (12,9,3,9), "Wrong bridge summary scope")
            item = value["parent_job"]; command_identity = ("bridge", "summarize")
            check_outputs(value, path.parent)
        elif scope == "swat_independent_numeric_audit" and value.get("module") in ("calibration", "bridge"):
            role = value["module"] + "_audit"
            require(value.get("independent_arithmetic_passed") is True, "Independent arithmetic did not pass")
            item = value["job"]
            if value["module"] == "calibration" and value.get("version") == 2:
                command_identity = ("audit_calibration_v2", None)
            else:
                require(value.get("version", 1) == 1, "Unsupported independent audit version")
                command_identity = ("audit", value["module"])
            check_outputs(value, path.parent)
            for name, digest in value["source_sha256"].items():
                source = Path(name) if Path(name).is_absolute() else ROOT / name
                require(sha(source) == digest, "Auditor source differs from the accepted receipt")
        else:
            raise ValueError(f"Unexpected completed receipt scope: {path}")
        require(role not in roles, "Duplicate scientific/audit role")
        name, job = complete_outer(item, *command_identity); required_jobs[name] = job
        roles[role] = descriptor(path); bodies[role] = value
    require(set(roles) == {"calibration_package", "bridge_summary", "calibration_audit", "bridge_audit"}, "Missing scientific/audit role")
    cal, ca = bodies["calibration_package"], bodies["calibration_audit"]
    require(descriptor(bound(cal["independent_audit"])) == roles["calibration_audit"], "Calibration package binds another audit")
    cal_freeze, cal_summary = bound(cal["producer_freeze"]), bound(cal["summary_receipt"])
    require(ca["producer_freeze_sha256"] == sha(cal_freeze) and ca["summary_receipt_sha256"] == sha(cal_summary), "Calibration audit belongs to another producer")
    summary = read(cal_summary)
    require(summary.get("status") == "COMPLETED" and summary.get("scope") == "swat_independent_normal_calibration_summary"
            and summary["producer_freeze_sha256"] == sha(cal_freeze), "Calibration summary identity differs")
    check_outputs(summary, cal_summary.parent)
    version = read(cal_freeze).get("version", 1)
    require(ca.get("version", 1) == version, "Calibration audit version differs from producer")
    if version == 2:
        verified = ca.get("recovery_verification", {})
        frozen = read(cal_freeze)
        require(verified.get("status") == "PASSED" and verified.get("version") == 2
                and verified.get("previous_freeze_sha256") == frozen["amendment"]["previous_freeze"]["sha256"]
                and verified.get("score_numerical_failures") == 3 and verified.get("label_recording_failures") == 2
                and verified.get("fresh_fits") == 6 and verified.get("previous_attempts_reused") is False
                and verified.get("checked_before_result_arrays") is True
                and verified.get("selected_modes") == frozen["amendment"]["selected_modes"],
                "V2 recovery was not independently authenticated")
    name, job = complete_outer(summary["job"], "calibration_v2_summary" if version == 2 else "calibration_summary", "summarize")
    required_jobs[name] = job
    require(ca["counts"] == dict(fits=6,point_rows=24,event_rows=420,full_label_runs=35,normal_operating_points=12), "Incomplete calibration audit")
    bridge, ba = bodies["bridge_summary"], bodies["bridge_audit"]
    bridge_freeze = bound(bridge["checkpoint_freeze"])
    require(ba["producer_freeze_sha256"] == sha(bridge_freeze) and ba["summary_receipt_sha256"] == roles["bridge_summary"]["sha256"], "Bridge audit belongs to another producer")
    require(ba["counts"] == dict(identities=12,new_fits=9,reused_originals=3,new_thresholds_verified=9,full_label_runs=35), "Incomplete bridge audit")
    return roles, required_jobs


def intervals(rows):
    changes = Counter()
    seconds = 0.
    for row in rows:
        if row.get("status") == "CANCELLED_BEFORE_START":
            require(row["seconds"] == 0 and row["start"] is None and row["end"] is None,
                    "An unstarted cancellation must have no execution interval")
            continue
        start, end = (datetime.fromisoformat(row[k]) for k in ("start", "end"))
        require(start.tzinfo is not None and end.tzinfo is not None and start <= end, "Invalid wrapper UTC interval")
        require(math.isfinite(row["seconds"]) and row["seconds"] >= 0, "Invalid elapsed runtime")
        seconds += row["seconds"]
        if start < end:
            changes[start] += 1; changes[end] -= 1
    active = peak = 0; union = 0.; previous = None
    for stamp, change in sorted(changes.items()):
        if active:
            union += (stamp - previous).total_seconds()
        active += change
        require(active >= 0, "Negative concurrent worker count")
        peak = max(peak, active); previous = stamp
    require(active == 0, "Unclosed wrapper interval")
    return dict(peak_concurrent_workers=peak, interval_union_hours=union/3600, summed_worker_hours=seconds/3600)


def administrative_cancellations(paths):
    result = {}
    for path in paths:
        path = Path(path).resolve(); value = read(path)
        require(sha(path) == CANCELLED_SHA, "Unreviewed administrative cancellation bytes")
        require(value.get("status") == "CANCELLED_BEFORE_START" and value.get("name") == CANCELLED_NAME
                and value.get("gpu") == "1" and value.get("id") == 391
                and value.get("socket") == SOCKETS["gpu1"], "Wrong administrative cancellation identity")
        require(value.get("prior_state") == "queued" and value.get("prior_row", "").split()[:3] == ["391", "queued", "(file)"]
                and f"--name {CANCELLED_NAME} " in value["prior_row"], "Missing original queued task evidence")
        require(value.get("removal_exit") == 0 and value.get("absent_after_removal") is True
                and value.get("wrapper_exists") is False and value.get("charged_worker_seconds") == 0
                and value.get("post_exit") == 255 and value.get("post_state") == ""
                and "The job 391 cannot be stated." in value.get("post_stderr", ""), "Cancellation was not confirmed before worker start")
        require(value["name"] not in result, "Duplicate cancellation receipt")
        result[value["name"]] = (value, descriptor(path))
    return result


def job_rows(cancellation_paths=()):
    """Discover late retries; only the one authenticated cancellation lacks a wrapper."""
    rows = []; names = set(); queue_ids = set(); cancellations = administrative_cancellations(cancellation_paths)
    for path in sorted((WRAPPERS / "submissions").glob("*.json")):
        submission = read(path)
        if not isinstance(submission, dict):
            continue
        argv = submission.get("command", [])
        if not any(isinstance(arg, str) and arg.startswith("experiments.swat20261118.") for arg in argv):
            continue
        name = submission["name"]; receipt = WRAPPERS / "jobs" / name / "receipt.json"
        gpu = str(submission["gpu"])
        require(gpu in ("0", "1", "cpu"), "Unexpected SWaT tsp resource")
        require(path.stem == name and name not in names, "Duplicate/misnamed submission")
        key = (submission["socket"], submission["tsp_id"])
        require(key not in queue_ids, "Two names claim the same tsp task")
        expected_socket = SOCKETS["cpu" if gpu == "cpu" else "gpu"+gpu]
        require(submission["socket"] == expected_socket, "Submission uses another queue socket")
        administrative = cancellations.get(name)
        if administrative:
            cancelled, item = administrative
            require(not receipt.exists() and not (receipt.parent / "stdout.log").exists()
                    and not (receipt.parent / "stderr.log").exists(), "Cancelled worker has execution artifacts")
            require(sha(path) == cancelled["submission_sha256"] and int(submission["tsp_id"]) == cancelled["id"]
                    and gpu == cancelled["gpu"] and submission["socket"] == cancelled["socket"], "Cancelled submission differs")
            job = dict(started_utc=None, ended_utc=None, seconds=0, status="CANCELLED_BEFORE_START",
                       exit_code=None, hostname=None, parent_commit=None)
            receipt_item = dict(path=None, sha256=None)
        else:
            require(receipt.is_file(), f"Missing wrapper without reviewed cancellation: {name}")
            job = read(receipt); receipt_item = descriptor(receipt)
            require(job["command"] == argv and str(job["gpu"]) == gpu and job["name"] == name
                    and job.get("threads") == 2 and job["status"] in ("FAILED", "COMPLETED")
                    and (job["status"] == "COMPLETED") == (job["exit_code"] == 0), f"Pending/inconsistent native job {name}")
            item = dict(path=None, sha256=None)
        names.add(name); queue_ids.add(key)
        rows.append(dict(name=name, gpu=gpu, id=int(submission["tsp_id"]), socket=submission["socket"],
            start=job["started_utc"], end=job["ended_utc"], seconds=job["seconds"], status=job["status"],
            exit_code=job["exit_code"], host=job["hostname"], submitted_revision=submission["source_commit"],
            executed_revision=job["parent_commit"], submission_path=str(path.resolve()), submission_sha256=sha(path),
            receipt_path=receipt_item["path"], receipt_sha256=receipt_item["sha256"], command=json.dumps(argv),
            administrative_receipt_path=item["path"], administrative_receipt_sha256=item["sha256"]))
    require(rows, "No SWaT wrappers found")
    require(set(cancellations) <= names, "Cancellation receipt has no matching campaign submission")
    return rows


def terminal_queues(rows):
    snapshots = {}; listings = {}
    for key, socket in SOCKETS.items():
        listing = subprocess.check_output(["tsp", "-l"], env=dict(os.environ, TS_SOCKET=socket), text=True, timeout=30)
        lines = listing.splitlines(); require(bool(lines), "Empty tsp listing")
        parsed = {}
        for line in lines[1:]:
            if not line.strip(): continue
            fields = line.split(maxsplit=5)
            require(len(fields) >= 2 and fields[0].isdigit(), "Unrecognized tsp listing row")
            task_id = int(fields[0]); require(task_id not in parsed, "Duplicate tsp ID in snapshot")
            parsed[task_id] = (fields, line)
        snapshots[key] = dict(header=lines[0], states=dict(Counter(v[0][1] for v in parsed.values())),
            listing_file=f"execution-queue-{key}.txt", listing_sha256=hashlib.sha256(listing.encode()).hexdigest())
        listings[f"execution-queue-{key}.txt"] = listing
        for row in [r for r in rows if r["socket"] == socket]:
            if row.get("status") == "CANCELLED_BEFORE_START":
                require(row["id"] not in parsed, "Cancelled tsp task unexpectedly remains in queue history")
                try:
                    subprocess.check_output(["tsp", "-s", str(row["id"])], env=dict(os.environ, TS_SOCKET=socket),
                                            text=True, stderr=subprocess.PIPE, timeout=30)
                except subprocess.CalledProcessError as error:
                    require(error.returncode == 255 and not error.output.strip()
                            and f"The job {row['id']} cannot be stated." in (error.stderr or ""),
                            "Removed-task query failed for an unexpected reason")
                else:
                    raise ValueError("Cancelled tsp task is still addressable")
                admin = read(row["administrative_receipt_path"])
                row.update(tsp_state="removed_before_start", tsp_exit_code=None, tsp_exit_code_mod256=None,
                    tsp_line_sha256=hashlib.sha256(admin["prior_row"].encode()).hexdigest())
                continue
            require(row["id"] in parsed, f"Campaign task absent from retained tsp history: {row['name']}")
            fields, original = parsed[row["id"]]
            state = subprocess.check_output(["tsp", "-s", str(row["id"])], env=dict(os.environ, TS_SOCKET=socket), text=True, timeout=30).strip()
            require(fields[1] == state == "finished" and len(fields) == 6, f"Campaign tsp task is not terminal: {row['name']}")
            require(fields[3].lstrip("-").isdigit(), "Invalid tsp E-Level")
            exit_code = int(fields[3])
            # This server can retain a signed E-Level (observed -15). Preserve
            # it verbatim; signed -15 and unsigned 241 compare equally modulo 256.
            require(exit_code % 256 == int(row["exit_code"]) % 256, f"Wrapper/tsp exit differs: {row['name']}")
            require(f"--name {row['name']} " in original, "tsp ID now names another task")
            row.update(tsp_state=state, tsp_exit_code=exit_code, tsp_exit_code_mod256=exit_code % 256,
                tsp_line_sha256=hashlib.sha256(original.encode()).hexdigest())
    # Full queues are preserved, but unrelated running/queued work does not change
    # whether this campaign's explicitly bound task IDs are terminal.
    return snapshots, listings


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return stream.getvalue()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write_exact(path, payload):
    """Resume only byte-identical outputs; never overwrite conflicting evidence."""
    if path.exists():
        require(path.read_bytes() == payload, f"Conflicting existing output: {path}")
        return
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def finish(paths, out, cancellation_paths=()):
    roles, required_jobs = completed_packages(paths)
    rows = job_rows(cancellation_paths); indexed = {r["name"]: r for r in rows}
    for name, item in required_jobs.items():
        require(name in indexed and indexed[name]["receipt_sha256"] == item["sha256"], "Critical predecessor is missing from the resource ledger")
    queues, listings = terminal_queues(rows)
    identity = dict(packages=roles, jobs=rows, execution_source_sha256=sha(__file__))
    identity_sha = hashlib.sha256(json_bytes(identity)).hexdigest()
    checkpoint = out / "execution-checkpoint.json"
    if checkpoint.exists():
        prepared = read(checkpoint)
        require(prepared["status"] == "PREPARED" and prepared["identity_sha256"] == identity_sha,
                "Prepared ledger inputs changed; preserve it and use a distinct output directory after review")
        require(prepared["payloads"].get("execution-jobs.csv") == csv_text(rows), "Prepared job table differs from authenticated jobs")
        report = prepared["report"]
        require(report["packages"] == roles and report["identity_sha256"] == identity_sha
                and report["status_counts"] == dict(Counter(r["status"] for r in rows))
                and report["resources"] == {g:intervals([r for r in rows if r["gpu"] == g]) for g in ("0","1","cpu")},
                "Prepared resource summary no longer matches authenticated inputs")
    else:
        require(not (out / "execution-complete.json").exists(), "Existing completion has no matching resumable checkpoint")
        payloads = {"execution-jobs.csv": csv_text(rows), **listings}
        report = dict(status="COMPLETED", utc=datetime.now(timezone.utc).isoformat(), packages=roles,
            scope="All SWaT task wrappers, including failed/superseded attempts and late stable retries; the single authenticated pre-start cancellation is listed with zero charged time and no execution interval. Queue wait, historical training and controller daemons are excluded.",
            status_counts=dict(Counter(r["status"] for r in rows)), failed=[r["name"] for r in rows if r["status"] == "FAILED"],
            cancelled_before_start=[r["name"] for r in rows if r["status"] == "CANCELLED_BEFORE_START"],
            queues=queues, resources={g:intervals([r for r in rows if r["gpu"] == g]) for g in ("0","1","cpu")},
            identity_sha256=identity_sha, execution_source_sha256=identity["execution_source_sha256"],
            scientific_bulk_artifacts_rehashed=False, closure_run_directly_not_through_tsp=True,
            output_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in payloads.items()})
        report["job_table_sha256"] = report["output_sha256"]["execution-jobs.csv"]
        prepared = dict(status="PREPARED", identity_sha256=identity_sha, report=report, payloads=payloads)
        # Check for an old CSV-only interruption before recording our checkpoint.
        for name,text in payloads.items():
            if (out/name).exists(): require((out/name).read_bytes() == text.encode(), "Existing interrupted output has different content")
        write_exact(checkpoint, json_bytes(prepared))
    for name,text in prepared["payloads"].items():
        write_exact(out/name, text.encode())
        require(sha(out/name) == prepared["report"]["output_sha256"][name], "Written artifact hash differs")
    write_exact(out/"execution-complete.json", json_bytes(prepared["report"]))
    return prepared["report"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-receipt", action="append", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--cancelled-before-start", action="append", type=Path, default=[])
    args = parser.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir/"execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(finish(args.completed_receipt, args.out_dir, args.cancelled_before_start), indent=2))


if __name__ == "__main__":
    main()
