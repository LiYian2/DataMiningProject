"""Record light resource and training progress samples on the two allocated devices."""
import argparse
import csv
import json
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WRAPPERS = ROOT / "results/redesign20261118"
OUT = ROOT / "results/swat20261118"
PROGRESS = re.compile(r"iters:\s*(\d+), epoch:\s*(\d+)")


def read_json(path):
    return json.loads(path.read_text())


def nvidia(query, fields):
    raw = subprocess.check_output(
        ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"], text=True)
    return list(csv.reader(raw.splitlines(), skipinitialspace=True))


def recent_progress(path):
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        stream.seek(max(path.stat().st_size - 24000, 0))
        tail = stream.read().decode(errors="replace")
    pairs = PROGRESS.findall(tail)
    speeds = re.findall(r"speed:\s*([0-9.]+)s/iter", tail)
    return dict(last_iter=int(pairs[-1][0]), epoch=int(pairs[-1][1]),
                seconds_per_iter=float(speeds[-1]) if speeds else None) if pairs else {}


def sample():
    jobs = {}
    cancellation = OUT / "calibration-v1-recorder-retirement/cancelled-before-start.json"
    cancelled = read_json(cancellation) if cancellation.is_file() else {}
    for path in sorted((WRAPPERS / "submissions").glob("*.json")):
        entry = read_json(path)
        if not isinstance(entry, dict) or not any(
                "experiments.swat20261118." in arg for arg in entry.get("command", [])):
            continue
        folder = WRAPPERS / "jobs" / entry["name"]
        receipt = read_json(folder / "receipt.json") if (folder / "receipt.json").exists() else {}
        state = receipt.get("status", "QUEUED")
        if (not receipt and cancelled.get("status") == "CANCELLED_BEFORE_START"
                and cancelled.get("name") == entry["name"]
                and cancelled.get("socket") == entry["socket"] and cancelled.get("id") == entry["tsp_id"]):
            state = "CANCELLED_BEFORE_START"
        job = dict(gpu=entry["gpu"], state=state)
        if state == "RUNNING":
            job.update(recent_progress(folder / "stdout.log"))
        jobs[entry["name"]] = job
    return dict(utc=datetime.now(timezone.utc).isoformat(), counts=dict(Counter(j["state"] for j in jobs.values())),
                in_progress={name: r for name,r in jobs.items() if r["state"] in ("QUEUED","RUNNING","FAILED")},
                gpu=nvidia("gpu","index,memory.used,utilization.gpu,power.draw"),
                processes=nvidia("compute-apps","gpu_uuid,pid,used_gpu_memory"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=0, help="Repeat sampling until the cross-module completion receipt exists.")
    args = parser.parse_args()
    if not args.interval:
        print(json.dumps(sample()))
        return
    if args.interval < 30:
        parser.error("Periodic resource sampling must be at least 30 seconds apart")
    dest = OUT / "resource-samples.jsonl"
    OUT.mkdir(exist_ok=True,parents=True)
    import fcntl
    with dest.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (OUT / "execution-complete.json").exists():
            try:
                observation = sample()
            except (OSError, subprocess.CalledProcessError) as exc:
                observation = dict(utc=datetime.now(timezone.utc).isoformat(), observation_error=str(exc))
            stream.write(json.dumps(observation) + "\n")
            stream.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
