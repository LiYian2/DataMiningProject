"""Run one tsp task with a durable receipt and captured stdout/stderr."""
import argparse
import datetime
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--gpu", choices=("0", "1", "cpu", "slurm"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    assert command
    out = ROOT / "results/redesign20261118/jobs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    if args.gpu == "slurm":
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("slurm mode requires an allocated GPU and scheduler visibility")
        visible_devices = os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        visible_devices = "" if args.gpu == "cpu" else args.gpu
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads),
               CUDA_VISIBLE_DEVICES=visible_devices,
               PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    receipt = dict(name=args.name, hostname=socket.gethostname(), pid=os.getpid(), gpu=args.gpu,
                   cuda_visible_devices=visible_devices, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                   command=command, threads=args.threads,
                   parent_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                   started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), status="RUNNING")
    def save():
        temporary = out / "receipt.json.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(out / "receipt.json")
    save()
    tick = time.perf_counter()
    with (out / "stdout.log").open("w") as stdout, (out / "stderr.log").open("w") as stderr:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
    receipt.update(status="COMPLETED" if result.returncode == 0 else "FAILED", exit_code=result.returncode,
                   seconds=time.perf_counter()-tick,
                   ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    save()
    print(json.dumps(receipt), flush=True)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
