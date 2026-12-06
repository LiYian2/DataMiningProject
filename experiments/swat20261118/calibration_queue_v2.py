"""Submit the six corrected fits ahead of later bridge jobs, on their designated A40s."""
import argparse
import os
import subprocess

from .training_queue import BINDINGS, OLD, PYTHON, SWAT, checked_submit, read, wait_all
from experiments.redesign20261118 import campaign

MODULE = "experiments.swat20261118.calibration_v2"
PACKAGE = SWAT / "calibration-v2"
FREEZE = "swat-calibration-freeze-v2"


def freeze():
    command = [PYTHON, "-B", "-m", MODULE, "freeze", "--package-dir", str(PACKAGE),
               "--previous-package", str(SWAT / "calibration-v1"),
               "--main-receipt", str(OLD / "main-package-receipt.json"),
               "--job-name", FREEZE, "--threads", "2"]
    checked_submit(FREEZE, "cpu", command)
    wait_all([FREEZE])


def submit_fits():
    wait_all([FREEZE])
    manifest = read(PACKAGE / "commands.json")
    if manifest["freeze"]["sha256"] != campaign.sha(PACKAGE / "freeze.json"):
        raise ValueError("Corrected fit manifest does not bind the formal freeze")
    rows = [r for r in manifest["commands"] if r["stage"] == "fit"]
    tasks = {r["id"]: r for r in rows}
    expected = {k for k in BINDINGS if k.startswith("calibration-")}
    if len(rows) != 6 or set(tasks) != expected:
        raise ValueError("Expected both configurations at exactly three frozen seeds")
    # Calibration has a six-model barrier; bridge jobs already running keep their slots.
    order = {0: ["calibration-score-2021", "calibration-label-2021"],
             1: ["calibration-score-3021", "calibration-score-4021",
                 "calibration-label-3021", "calibration-label-4021"]}
    for gpu, identities in order.items():
        for identity in reversed(identities):
            task = tasks[identity]
            if gpu != BINDINGS[identity] or MODULE not in task["command"]:
                raise ValueError("Fit binding or versioned module mismatch")
            submission = checked_submit(task["job_name"], gpu, task["command"])
            env = dict(os.environ, TS_SOCKET=submission["socket"])
            job_id = str(submission["tsp_id"])
            state = subprocess.check_output(["tsp", "-s", job_id], env=env, text=True).strip()
            if state == "queued":
                subprocess.run(["tsp", "-u", job_id], env=env, check=True)
            elif state not in ("running", "finished"):
                raise RuntimeError(f"Unexpected tsp state {state} for {identity}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fits"))
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else submit_fits)()
