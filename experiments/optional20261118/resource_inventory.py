"""Summarize the recorded wrapper intervals for the completed optional modules."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
MODULES = ("hai", "copy_prior", "gdn", "partner")
PACKAGES = {
    "hai": "hai-v1/complete.json",
    "copy_prior": "copy-prior-v2/summary/receipt.json",
    "gdn": "gdn-v1/package_receipt.json",
    "partner": "partner-v1/package_receipt.json",
}


def interval_seconds(rows):
    intervals = sorted((datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"])) for r in rows)
    merged = []
    for start, end in intervals:
        if end < start:
            raise ValueError("invalid UTC interval")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum((end - start).total_seconds() for start, end in merged)


def collect_jobs(directory):
    rows = []
    for path in sorted(directory.glob("*/receipt.json")):
        raw = path.read_bytes()
        job = json.loads(raw)
        command = " ".join(job["command"])
        module = next((m for m in MODULES if f"experiments.optional20261118.{m}" in command), None)
        if job["name"] == "partner-acceptance-v1":
            script = ROOT / "results/optional20261118/partner-v1-control/acceptance.py"
            if job["command"][-1] != str(script):
                raise ValueError(f"Unexpected partner acceptance script {path}")
            module = "partner"
        if module is None:
            continue
        if job["status"] not in ("FAILED", "COMPLETED"):
            raise ValueError(f"Incomplete optional job {path}")
        rows.append(dict(module=module, job=job["name"], host=job["hostname"], gpu=job["gpu"],
                         status=job["status"], exit_code=job["exit_code"], seconds=job["seconds"],
                         start=job["started_utc"], end=job["ended_utc"], threads=job["threads"],
                         commit=job["parent_commit"], receipt_sha256=hashlib.sha256(raw).hexdigest(),
                         source_path=str(path)))
    if {row["module"] for row in rows} != set(MODULES):
        raise ValueError("Missing optional job group")
    audits = {"partner-acceptance-v1", "optional-gdn-review-v1",
              "opt-copyprior-independent-review-v2", "opt-hai-point-audit-v1"}
    if not audits <= {row["job"] for row in rows if row["status"] == "COMPLETED"}:
        raise ValueError("Missing independent audit")
    return rows


def main():
    output = ROOT / "results/optional20261118"
    bindings = {}
    for module, name in PACKAGES.items():
        raw = (output / name).read_bytes()
        if json.loads(raw)["status"] != "COMPLETED":
            raise ValueError(f"{module} has not completed")
        bindings[module] = dict(path=name, sha256=hashlib.sha256(raw).hexdigest())
    rows = collect_jobs(ROOT / "results/redesign20261118/jobs")
    table = output / "optional-jobs-v1.csv"
    with table.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        if row["gpu"] in ("0", "1"):
            groups[(row["host"], row["gpu"])].append(row)
    summary = dict(
        utc=datetime.now(timezone.utc).isoformat(), packages=bindings,
        scope="optional module job wrappers with native duration; excludes queue waits and work outside wrappers",
        status_counts=dict(Counter(r["status"] for r in rows)), module_counts=dict(Counter(r["module"] for r in rows)),
        worker_hours={g: sum(r["seconds"] for r in rows if r["gpu"] == g)/3600 for g in ("0","1","cpu")},
        container_binding_interval_union_hours={f"{host}/{gpu}": interval_seconds(items)/3600 for (host,gpu),items in groups.items()},
        jobs_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        failed=[r["job"] for r in rows if r["status"] == "FAILED"],
    )
    with (output / "optional-resources-v1.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
