"""Close the SWaT execution ledger from native tsp submissions and wrapper receipts."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WRAPPERS = ROOT / "results/redesign20261118"
OUT = ROOT / "results/swat20261118"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def intervals(rows):
    events = sorted((datetime.fromisoformat(r[key]), change)
                    for r in rows for key, change in (("start", 1), ("end", -1)))
    active = peak = 0
    union = 0.0
    previous = None
    for stamp, change in events:
        if active:
            union += (stamp - previous).total_seconds()
        active += change
        peak = max(peak, active)
        previous = stamp
    if active:
        raise ValueError("Unclosed wrapper interval")
    return dict(peak_concurrent_workers=peak, interval_union_hours=union / 3600,
                summed_worker_hours=sum(r["seconds"] for r in rows) / 3600)


def job_rows():
    rows = []
    for path in sorted((WRAPPERS / "submissions").glob("*.json")):
        submission = read(path)
        if not isinstance(submission, dict):
            continue
        argv = submission.get("command", [])
        if not any("experiments.swat20261118." in arg for arg in argv):
            continue
        name = submission["name"]
        receipt = WRAPPERS / "jobs" / name / "receipt.json"
        job = read(receipt)
        if (job["command"] != argv or str(submission["gpu"]) != str(job["gpu"])
                or job["name"] != name or job["status"] not in ("FAILED", "COMPLETED")
                or (job["status"] == "COMPLETED") != (job["exit_code"] == 0)):
            raise ValueError(f"Pending or inconsistent native job {name}")
        rows.append(dict(name=name, gpu=job["gpu"], id=submission["tsp_id"], socket=submission["socket"],
                         start=job["started_utc"], end=job["ended_utc"], seconds=job["seconds"],
                         status=job["status"], exit_code=job["exit_code"], host=job["hostname"],
                         submitted_revision=submission["source_commit"], executed_revision=job["parent_commit"],
                         submission_sha256=sha(path), receipt_sha256=sha(receipt), command=json.dumps(argv)))
    return rows


def terminal_queues():
    queues = {}
    for key in ("cpu", "gpu0", "gpu1"):
        socket = f"/tmp/catch-redesign-20261118-{key}.sock"
        listing = subprocess.check_output(["tsp", "-l"], env=dict(os.environ, TS_SOCKET=socket), text=True)
        lines = listing.splitlines()
        states = dict(Counter(line.split()[1] for line in lines[1:] if line.strip()))
        if set(states) - {"finished", "skipped"}:
            raise ValueError(f"Nonterminal {key} queue: {states}")
        queues[key] = dict(header=lines[0], states=states, listing_sha256=hashlib.sha256(listing.encode()).hexdigest())
    return queues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed-receipt", action="append", type=Path, required=True)
    args = parser.parse_args()
    if len(set(p.resolve() for p in args.completed_receipt)) != 4:
        parser.error("Supply both science packages and their two independent audit receipts.")
    packages = {}
    for path in args.completed_receipt:
        if read(path).get("status") not in ("COMPLETED", "PASSED"):
            raise ValueError(f"Unfinished package {path}")
        packages[str(path.resolve().relative_to(ROOT))] = sha(path)
    rows = job_rows()
    if not rows:
        raise ValueError("No SWaT jobs found")
    queues = terminal_queues()
    report = dict(status="COMPLETED", utc=datetime.now(timezone.utc).isoformat(), packages=packages,
                  scope="All native SWaT task wrappers, including failed attempts. Queue waits and historical training are excluded.",
                  status_counts=dict(Counter(r["status"] for r in rows)), failed=[r["name"] for r in rows if r["status"] == "FAILED"],
                  queues=queues, resources={g: intervals([r for r in rows if r["gpu"] == g]) for g in ("0","1","cpu")})
    table = OUT / "execution-jobs.csv"
    with table.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["job_table_sha256"] = sha(table)
    with (OUT / "execution-complete.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
