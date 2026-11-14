"""Shared course-compute receipts and immutable input checks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/issue4"
NORMAL = ROOT / "results/evidence_paths/factorial-normal-data-v1"
ATTACK = ROOT / "results/evidence_paths/factorial-attacks-v1/attack_inputs"
LABEL = ROOT / "results/evidence_paths/ridge-attacks-v1"
WIDTH = 2048
SEEDS = (2021, 3021, 4021)
CELLS = ("visible-real", "visible-copy", "hidden-real", "hidden-copy")
EXTRAS = ["DM-PWIT-03", "DM-HT01-D", "DM-TWIT-04"]
PERIODS = [(role + str(r), r, a, b) for role, a, b in
           (("validation", 198656, 231424), ("calibration", 233472, 266240))
           for r in (1, 2)] + [("train3", 3, 0, 124928)]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, values):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def checked(path, reference):
    name = str(path.relative_to(ROOT))
    assert sha(path) == reference[name], name
    return reference[name]


def receipt():
    user = subprocess.check_output(["id", "-un"], text=True).strip()
    assert user == "aiaa3111_l02_011"
    job = os.environ["SLURM_JOB_ID"]
    host = socket.gethostname()
    assert not host.startswith("mgmt")
    return dict(user=user, slurm_job=job, node=host,
                source_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip())
