"""Submit the two SWaT modules' frozen commands to the existing single-card queues."""
import argparse
import json
import time
from pathlib import Path

from experiments.redesign20261118 import campaign
from experiments.redesign20261118.secondary_control import checked_submit

ROOT = campaign.ROOT
SWAT = ROOT / "results/swat20261118"
PYTHON = str(ROOT / ".venv/bin/python")
OLD = campaign.OUT
CAL = "experiments.swat20261118.calibration_run"
BRIDGE = "experiments.swat20261118.bridge_core"

# Five of nine full-cost bridge fits run on card 0. Card 1 gets the extra
# shorter-score and reduced-prefix label fits, balancing the expected finish.
BINDINGS = {
    "calibration-score-2021": 0, "calibration-score-3021": 1,
    "calibration-label-2021": 0, "calibration-label-3021": 1,
    "calibration-score-4021": 1, "calibration-label-4021": 1,
    "label-strict-current-2021": 0, "label-released-current-3021": 1,
    "label-strict-released-4021": 0, "label-strict-current-4021": 1,
    "label-released-current-2021": 0, "label-strict-released-3021": 1,
    "label-strict-current-3021": 0, "label-released-current-4021": 1,
    "label-strict-released-2021": 0,
}


def read(path):
    return json.loads(path.read_text())


def wait_all(names):
    while True:
        completed = 0
        for name in names:
            path = OLD / "jobs" / name / "receipt.json"
            row = read(path) if path.exists() else {}
            if row.get("status") == "FAILED":
                raise RuntimeError(f"{name} failed; inspect {path.parent}")
            completed += row.get("status") == "COMPLETED" and row.get("exit_code") == 0
        if completed == len(names):
            return
        time.sleep(20)


def launch(module, leading_pair=False):
    version = "v2" if module == "bridge" else "v1"
    package = SWAT / f"{module}-{version}"
    name = f"swat-{module}-freeze-{version}"
    if module == "calibration":
        cmd = [PYTHON, "-B", "-m", CAL, "freeze", "--package-dir", str(package),
               "--job-name", name, "--threads", "2", "--main-receipt", str(OLD / "main-package-receipt.json")]
    else:
        cmd = [PYTHON, "-B", "-m", BRIDGE, "freeze-plan", "--out", str(package),
               "--official-freeze", str(OLD / "official-freeze.json"), "--official-suite", str(OLD / "official-suite.json")]
    checked_submit(name, "cpu", cmd)
    wait_all([name])
    if module == "bridge":
        bundle = read(package / "fit_commands.json")
        if bundle["plan"]["sha256"] != campaign.sha(package / "plan.json"):
            raise ValueError("Bridge command manifest plan mismatch")
        tasks = bundle["tasks"]
        expected = {k for k in BINDINGS if k.startswith("label-")}
    else:
        bundle = read(package / "commands.json")
        if bundle["freeze"]["sha256"] != campaign.sha(package / "freeze.json"):
            raise ValueError("Calibration command manifest freeze mismatch")
        tasks = [t for t in bundle["commands"] if t["stage"] == "fit"]
        expected = {k for k in BINDINGS if k.startswith("calibration-")}
    by_id = {t["id"]: t for t in tasks}
    if len(by_id) != len(tasks) or set(by_id) != expected:
        raise ValueError("The frozen fit identities differ from the 6+9 plan")
    admitted_cards = set()
    submitted = 0
    for identity, gpu in BINDINGS.items():
        if identity in by_id and (not leading_pair or gpu not in admitted_cards):
            task = by_id[identity]
            job = task.get("job_name", f"swat-bridge-{identity}-{version}")
            checked_submit(job, gpu, task["command"])
            admitted_cards.add(gpu)
            submitted += 1
    print(f"{module}: {submitted}/{len(tasks)} formal fits submitted or recovered", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=("calibration", "bridge"))
    parser.add_argument("--leading-pair", action="store_true", help="Start one fit per card while the other module freezes.")
    args = parser.parse_args()
    launch(args.module, args.leading_pair)
