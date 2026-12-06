"""Prioritize already submitted short calibration/evaluation jobs on the two A40s."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .queue_observe import recent_progress
from .training_queue import OLD, SWAT, read
from experiments.redesign20261118.campaign import sha

CONTROL = SWAT / "calibration-v2-post-control"
MIB = 1024 ** 2


def tsp(gpu, *args):
    socket = f"/tmp/catch-redesign-20261118-gpu{gpu}.sock"
    return subprocess.check_output(["tsp", *args], env=dict(os.environ, TS_SOCKET=socket), text=True).strip()


def device_free(gpu):
    text = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    return int(text.strip())


def thresholds():
    result = {}
    for profile in ("score", "label"):
        folder = SWAT / f"inference-memory-{profile}-debug-v1"
        receipt = read(folder / "receipt.json")
        metrics = folder / "measurements.json"
        if (receipt["status"] != "COMPLETED" or receipt["profile"] != profile or receipt["actual_batches"] != 3
                or receipt["output_sha256"][metrics.name] != sha(metrics)):
            raise RuntimeError("Incomplete same-profile resource measurement")
        reference = read(metrics)["suggested_headroom"]["suggested_min_free_bytes"]
        # Add one GiB for the compute-node driver difference and round to a full GiB.
        gib = 1024 * MIB
        result[profile] = ((reference + gib - 1) // gib + 1) * 1024
    return result


def log(stream, action, **data):
    stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), action=action, **data)) + "\n")
    stream.flush()


def advance(gpu, tasks, limits, stream):
    queued = []
    statuses = []
    for t in tasks:
        path = OLD / "submissions" / (t["name"] + ".json")
        if not path.is_file():
            statuses.append("UNSUBMITTED")
            continue
        sub = read(path)
        if sub["command"] != t["command"] or str(sub["gpu"]) != gpu:
            raise ValueError("Submission differs from frozen postprocessing task")
        wrapper = OLD / "jobs" / t["name"] / "receipt.json"
        state = read(wrapper)["status"] if wrapper.is_file() else "QUEUED"
        if state == "FAILED":
            raise RuntimeError(f"Inspect failed short task {t['name']}")
        statuses.append(state)
        if state == "QUEUED":
            queued.append((t, str(sub["tsp_id"])))
    if not queued or "RUNNING" in statuses:
        return all(s == "COMPLETED" for s in statuses)

    task, job_id = queued[0]
    rows = [line.split() for line in tsp(gpu, "-l").splitlines()[1:]]
    waiting = [r for r in rows if r[1] == "queued"]
    if not waiting or tsp(gpu, "-s", job_id) != "queued":
        return False
    if waiting[0][0] != job_id:
        tsp(gpu, "-u", job_id)
        log(stream, "PRIORITY", gpu=gpu, job=task["name"], id=job_id)
    running = [r for r in rows if r[1] == "running"]
    # Only two established bridge fits may receive one additional short forward job.
    if len(running) != 2 or tsp(gpu, "-S") != "2":
        return False
    names = []
    for row in running:
        name = next((x[1:].split("]", 1)[0] for x in row if x.startswith("[")), "")
        if not (name.startswith("swat-bridge-label-") and name.endswith("-v2")):
            return False
        progress = recent_progress(OLD / "jobs" / name / "stdout.log")
        if not progress or (progress["epoch"] == 1 and progress["last_iter"] < 100):
            return False
        names.append(name)
    profile = task["id"].split("-")[1]
    free = device_free(gpu)
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    host_free = next(int(x.split()[1]) for x in meminfo if x.startswith("MemAvailable:")) // 1024
    if free < limits[profile] or host_free < 12000 or tsp(gpu, "-s", job_id) != "queued":
        return False
    waiting = [r for r in tsp(gpu, "-l").splitlines()[1:] if r.split()[1] == "queued"]
    if not waiting or waiting[0].split()[0] != job_id:
        return False
    tsp(gpu, "-S", "3")
    try:
        for _ in range(80):
            if tsp(gpu, "-s", job_id) == "running":
                break
            time.sleep(.1)
        else:
            raise RuntimeError(f"Named short worker did not start: {task['name']}")
    finally:
        tsp(gpu, "-S", "2")
    log(stream, "THIRD_SHORT_WORKER", gpu=gpu, job=task["name"], id=job_id, peers=names,
        free_mib=free, min_free_mib=limits[profile], host_available_mib=host_free, restored_slots=2)
    return False


def run(stage):
    tasks = [t for t in read(CONTROL / "commands.json") if t["stage"] == stage]
    if len(tasks) != 6 or len({t["id"] for t in tasks}) != 6:
        raise ValueError("Expected six distinct postprocessing tasks")
    limits = thresholds()
    with (SWAT / f"short-queue-{stage}.jsonl").open("a") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log(out, "START", stage=stage, min_free_mib=limits, post_plan_sha256=sha(CONTROL / "commands.json"))
        while True:
            if read(CONTROL / "status.json")["status"] == "FAILED":
                raise RuntimeError("Scientific controller stopped")
            # The scientific controller owns every submission and all data-access gates.
            done = [advance(g, [t for t in tasks if str(t["gpu"]) == g], limits, out) for g in ("0","1")]
            if all(done):
                log(out, "COMPLETE", stage=stage)
                return
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    run(parser.parse_args().stage)
