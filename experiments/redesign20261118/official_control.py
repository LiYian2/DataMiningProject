"""Integrity barriers and isolated retries for the frozen official SWaT runner.

The original official.py is intentionally unchanged while existing fits run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED = {(profile, seed) for profile in ("score", "label") for seed in (2021, 3021, 4021)}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def original():
    try:
        from . import official
    except ImportError:
        import official
    return official


def completed_attempt(path):
    path = Path(path).resolve()
    if (path / "fit.json").is_file():
        candidates = [path]
    else:
        candidates = [path / mode for mode in ("released", "stable")
                      if (path / mode / "fit.json").is_file() and
                      read(path / mode / "status.json").get("status") == "COMPLETED"]
    if len(candidates) != 1 or read(candidates[0] / "status.json").get("status") != "COMPLETED":
        raise ValueError(f"expected exactly one completed official attempt at {path}")
    return candidates[0]


def fit_auto(args):
    parent = Path(args.out).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    if any((parent / name).exists() for name in ("released", "stable", "control_status.json")):
        raise FileExistsError("official fit-auto preserves all prior attempts; use a new output directory")
    attempts = []
    for mode in ("released", "stable"):
        out = parent / mode
        command = [sys.executable, str(HERE / "official.py"), "fit", "--profile", args.profile,
                   "--seed", str(args.seed), "--threads", str(args.threads), "--mode", mode, "--out", str(out)]
        save(parent / "control_status.json", dict(status="RUNNING", profile=args.profile,
             seed=args.seed, current_mode=mode, attempts=attempts, command=command,
             controller_sha256=sha(__file__)))
        returned = subprocess.run(command, check=False)
        status = read(out / "status.json") if (out / "status.json").exists() else {}
        lines = [line.strip() for line in status.get("traceback", "").splitlines() if line.strip()]
        exception = lines[-1] if lines else ""
        attempts.append(dict(mode=mode, path=str(out), returncode=returned.returncode,
                             status=status.get("status"), final_exception=exception,
                             status_sha256=sha(out / "status.json") if (out / "status.json").exists() else None))
        if returned.returncode == 0 and status.get("status") == "COMPLETED":
            save(parent / "control_status.json", dict(status="COMPLETED", attempts=attempts,
                 selected_attempt=str(out), controller_sha256=sha(__file__)))
            return
        retry = (mode == "released" and status.get("status") == "FAILED" and
                 exception.startswith("FloatingPointError:"))
        if not retry:
            save(parent / "control_status.json", dict(status="FAILED", attempts=attempts,
                 fallback_allowed=False, controller_sha256=sha(__file__)))
            raise SystemExit(returned.returncode or 1)
    raise AssertionError("unreachable")


def cache_identity():
    module = original()
    cache = module.CACHE.resolve()
    identity = {name:sha(cache / name) for name in ("manifest.json", "features.npy", "labels.npy")}
    manifest = read(cache / "manifest.json")
    source = Path(manifest["source"])
    if not source.is_absolute():
        source = module.ROOT / source
    if sha(source) != manifest["sha256"]:
        raise ValueError("official raw data changed since cache preparation")
    return dict(path=str(cache), sha256=identity, raw_path=str(source.resolve()),
                raw_sha256=manifest["sha256"]), manifest


def freeze(args):
    module = original()
    directories = [completed_attempt(path) for path in args.fit]
    if len(directories) != 6 or len(set(directories)) != 6:
        raise ValueError("freeze requires six distinct completed fit directories")
    cache, dataset = cache_identity()
    current_sources = module.sources()
    rows = []
    for folder in directories:
        meta = read(folder / "fit.json")
        if meta["sources"] != current_sources:
            raise ValueError("official implementation changed since fit")
        if meta["dataset"] != dataset:
            raise ValueError("official cache manifest differs from fit dataset receipt")
        if meta["checkpoint_sha256"] != sha(folder / "checkpoint.pt"):
            raise ValueError("checkpoint differs from completed fit receipt")
        if meta["scaler_sha256"] != sha(folder / "scaler.pkl"):
            raise ValueError("scaler differs from completed fit receipt")
        rows.append(dict(path=str(folder), profile=meta["profile"], seed=meta["seed"], mode=meta["mode"],
                         checkpoint_sha256=sha(folder / "checkpoint.pt"),
                         scaler_sha256=sha(folder / "scaler.pkl"),
                         rng_sha256=sha(folder / "inference_rng.pt"),
                         fit_sha256=sha(folder / "fit.json"),
                         status_sha256=sha(folder / "status.json"),
                         parent_commit=meta["parent_commit"], catch_commit=meta["catch_commit"],
                         script=meta["script"], script_sha256=meta["script_sha256"]))
    if {(row["profile"], row["seed"]) for row in rows} != EXPECTED:
        raise ValueError("freeze must contain exactly score/label × seeds2021/3021/4021")
    if Path(args.out).exists():
        raise FileExistsError("freeze is immutable; choose a new path")
    save(args.out, dict(schema_version=1, allow_attack_evaluation=True, fits=rows,
         official_source_sha256=current_sources, controller_sha256=sha(__file__), cache=cache,
         independent_normal_calibration=False,
         protocol="native published score/label; six distinct fits, full identity barrier"))


def validate_frozen(path):
    module = original()
    frozen = read(path)
    rows = frozen.get("fits", [])
    if frozen.get("allow_attack_evaluation") is not True or len(rows) != 6:
        raise ValueError("official attack evaluation is not authorized by this freeze")
    if {(row["profile"], row["seed"]) for row in rows} != EXPECTED or len({row["path"] for row in rows}) != 6:
        raise ValueError("six unique official profile/seed identities required")
    if frozen["controller_sha256"] != sha(__file__) or frozen["official_source_sha256"] != module.sources():
        raise ValueError("official source or controller changed after freeze")
    cache, dataset = cache_identity()
    if cache != frozen["cache"]:
        raise ValueError("official cached arrays or raw data changed after freeze")
    for row in rows:
        folder = Path(row["path"])
        if not folder.is_absolute():
            folder = module.ROOT / folder
        for filename, key in (("checkpoint.pt", "checkpoint_sha256"), ("scaler.pkl", "scaler_sha256"),
                              ("inference_rng.pt", "rng_sha256"), ("fit.json", "fit_sha256"),
                              ("status.json", "status_sha256")):
            if sha(folder / filename) != row[key]:
                raise ValueError(f"frozen official artifact changed: {folder / filename}")
        meta = read(folder / "fit.json")
        if (meta["profile"], meta["seed"], meta["mode"]) != (row["profile"], row["seed"], row["mode"]):
            raise ValueError("official metadata identity mismatch")
        if meta["dataset"] != dataset or meta["sources"] != module.sources():
            raise ValueError("official fit data/source no longer matches")
        if sha(module.ROOT / row["script"]) != row["script_sha256"]:
            raise ValueError("published profile script changed")
    return frozen


def evaluate(args):
    frozen = validate_frozen(args.freeze)
    folder = completed_attempt(args.fit)
    if str(folder) not in {str(Path(row["path"]).resolve()) for row in frozen["fits"]}:
        raise ValueError("selected fit is not in the complete frozen block")
    if (folder / "published_metrics.json").exists():
        raise FileExistsError("published evaluation already exists; preserve its stochastic score identity")
    original().evaluate(SimpleNamespace(out=folder, freeze=Path(args.freeze), threads=args.threads))
    save(folder / "control_evaluation_receipt.json", dict(freeze_sha256=sha(args.freeze),
         controller_sha256=sha(__file__), published_metrics_sha256=sha(folder / "published_metrics.json"),
         checkpoint_scaler_rng_cache_and_six_unique_fits_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit-auto")
    fit.add_argument("--profile", choices=("score", "label"), required=True)
    fit.add_argument("--seed", type=int, choices=(2021, 3021, 4021), required=True)
    fit.add_argument("--threads", type=int, default=2)
    fit.add_argument("--out", type=Path, required=True)
    freezing = commands.add_parser("freeze")
    freezing.add_argument("--fit", type=Path, action="append", required=True)
    freezing.add_argument("--out", type=Path, required=True)
    evaluating = commands.add_parser("evaluate")
    evaluating.add_argument("--fit", type=Path, required=True)
    evaluating.add_argument("--freeze", type=Path, required=True)
    evaluating.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    {"fit-auto":fit_auto, "freeze":freeze, "evaluate":evaluate}[args.command](args)


if __name__ == "__main__":
    main()
