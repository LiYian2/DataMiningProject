"""Explicit normal-selection stages and idempotent per-GPU tsp submissions."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/redesign20261118"
SEEDS = (2021, 3021, 4021)
CELLS = [dict(family="main", input=view, mask=mask, access="ordinary")
         for view in ("controller", "copy", "B") for mask in ("frequency", "shared")]
CELLS += [dict(family="access", input=view, mask="frequency", access=access)
          for view in ("controller", "copy") for access in ("visible", "hidden")]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cell_id(cell):
    if cell["family"] == "main":
        return f"main-{cell['input']}-{cell['mask']}"
    return f"access-{cell['input']}-{cell['access']}"


def submit(name, gpu, command, threads=2):
    ledger = OUT / "submissions" / f"{name}.json"
    if ledger.exists():
        return read(ledger)
    if (OUT / "jobs" / name).exists():
        raise RuntimeError(f"Job receipt exists without submission record: {name}")
    socket = f"/tmp/catch-redesign-20261118-gpu{gpu}.sock" if gpu != "cpu" else "/tmp/catch-redesign-20261118-cpu.sock"
    existing = subprocess.check_output(["tsp", "-l"], env=dict(os.environ, TS_SOCKET=socket), text=True)
    if f"[{name}]" in existing:
        raise RuntimeError(f"Queue already contains {name}; recover its ledger before any resubmission")
    argv = ["tsp", "-L", name, str(ROOT / ".venv/bin/python"), "-m", "experiments.redesign20261118.job",
            "--name", name, "--gpu", str(gpu), "--threads", str(threads), "--", *map(str, command)]
    job_id = subprocess.check_output(argv, cwd=ROOT, env=dict(os.environ, TS_SOCKET=socket), text=True).strip()
    result = dict(name=name, gpu=gpu, socket=socket, tsp_id=int(job_id), command=list(map(str, command)),
                  source_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                  submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(ledger, result)
    print(json.dumps(result), flush=True)
    return result


def select_window():
    rows = []
    for length in (256, 512, 2048):
        folder = OUT / f"pilots/window-L{length}"
        fit = read(folder / "fit.json")
        assert read(folder / "status.json")["status"] == "COMPLETED"
        assert fit["updates"] == 2000 and fit["seed"] == 9001 and fit["input"] == "B"
        assert fit["mask"] == "frequency" and fit["length"] == length
        rows.append(dict(length=length, validation_mse=fit["best_validation_mse"],
                         best_update=fit["best_update"], fit_sha256=sha(folder / "fit.json"),
                         checkpoint_sha256=fit["best_checkpoint_sha256"],
                         elapsed_seconds=fit["elapsed_seconds"], peak_gpu_bytes=fit["peak_gpu_bytes"]))
    winner = min(rows, key=lambda row: (row["validation_mse"], row["length"]))
    result = dict(length=winner["length"], batch_size=32, selection="minimum best normal validation target MSE; ties shorter L",
                  seed=9001, candidate_updates=2000, candidates=rows,
                  data_manifest_sha256=sha(OUT / "prepared-v2/manifest.json"), attack_predictions_read=False)
    write(OUT / "selection/window.json", result)
    print(json.dumps(result, indent=2))


def train_command(cell, out, seed, length, updates, resume=False):
    command = [ROOT / ".venv/bin/python", "-m", "experiments.redesign20261118.train",
               "--data-dir", OUT / "prepared-v2", "--out", out,
               "--input", cell["input"], "--mask", cell["mask"], "--access", cell["access"],
               "--length", length, "--updates", updates, "--seed", seed,
               "--batch-size", 32, "--threads", 2]
    if resume:
        command.append("--resume")
    return command


def budget_submit(updates):
    selected = read(OUT / "selection/window.json")
    assert updates in (2000, 4000, 8000)
    if updates > 2000:
        previous = read(OUT / f"selection/budget-{updates // 2}.json")
        assert not previous["all_plateau"]
    jobs = []
    for i, cell in enumerate(CELLS):
        ident = cell_id(cell)
        folder = OUT / "pilots/budget" / ident
        if updates > 2000:
            assert read(folder / "status.json")["status"] == "COMPLETED"
            assert read(folder / "fit.json")["updates"] == updates // 2
        jobs.append(submit(f"budget-{ident}-u{updates}", i % 2,
                           train_command(cell, folder, 9001, selected["length"], updates, updates > 2000)))
    write(OUT / f"selection/budget-submissions-{updates}.json", jobs)


def budget_select(updates):
    rows = []
    for cell in CELLS:
        ident = cell_id(cell)
        folder = OUT / "pilots/budget" / ident
        fit, history = read(folder / "fit.json"), read(folder / "history.json")
        assert read(folder / "status.json")["status"] == "COMPLETED" and fit["updates"] == updates
        before = min(row["validation_mse"] for row in history if row["update"] <= updates - 1000)
        after = min(row["validation_mse"] for row in history if row["update"] <= updates)
        relative = (before-after) / max(abs(before), 1e-12)
        rows.append(dict(id=ident, **cell, updates=updates, previous_best=before, current_best=after,
                         relative_improvement_last_1000=relative, plateau=relative < .01,
                         fit_sha256=sha(folder / "fit.json"), best_checkpoint_sha256=fit["best_checkpoint_sha256"]))
    all_plateau = all(row["plateau"] for row in rows)
    result = dict(updates=updates, cells=rows, all_plateau=all_plateau, normal_only=True,
                  chosen=all_plateau or updates == 8000,
                  reason="all ten cells below1%" if all_plateau else ("fixed maximum8000; report residual nonconvergence" if updates == 8000 else "extend entire matrix"))
    write(OUT / f"selection/budget-{updates}.json", result)
    if result["chosen"]:
        write(OUT / "selection/budget.json", result)
    print(json.dumps(result, indent=2))


def formal_submit():
    window, budget, draws = [read(OUT / "selection" / f"{name}.json") for name in ("window", "budget", "draws")]
    assert budget["chosen"] and draws["draws"] in (8, 16)
    jobs = []
    for seed_index, seed in enumerate(SEEDS):
        for i, cell in enumerate(CELLS):
            ident = f"{cell_id(cell)}-{seed}"
            jobs.append(submit(f"fit-{ident}", (i+seed_index) % 2,
                train_command(cell, OUT / "fits" / ident, seed, window["length"], budget["updates"])))
    write(OUT / "selection/formal-submissions.json", jobs)


def mc_submit():
    assert read(OUT / "selection/budget.json")["chosen"]
    for i, cell in enumerate(CELLS):
        ident = cell_id(cell)
        folder = OUT / "pilots/budget" / ident
        fit = read(folder / "fit.json")
        submit(f"mc-{ident}", i % 2, [ROOT / ".venv/bin/python", "-m",
            "experiments.redesign20261118.mc_diagnostic", "--checkpoint", folder / fit["best_checkpoint"],
            "--data-dir", OUT / "prepared-v2", "--out", OUT / "selection" / f"mc-{ident}.json", "--threads", 2])


def mc_select():
    records = [read(OUT / "selection" / f"mc-{cell_id(cell)}.json") for cell in CELLS]
    assert all(row["status"] == "COMPLETED" and row["normal_only"] for row in records)
    result = dict(draws=max(row["recommend_draws"] for row in records),
                  decision_rule=records[0]["decision_rule"], cells=records, attack_predictions_read=False)
    write(OUT / "selection/draws.json", result)
    print(json.dumps(dict(draws=result["draws"], cells=len(records)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select-window", "budget-submit", "budget-select", "mc-submit", "mc-select", "formal-submit"))
    parser.add_argument("--updates", type=int, choices=(2000, 4000, 8000))
    args = parser.parse_args()
    if args.stage == "select-window":
        select_window()
    elif args.stage == "budget-submit":
        budget_submit(args.updates)
    elif args.stage == "budget-select":
        budget_select(args.updates)
    elif args.stage == "mc-submit":
        mc_submit()
    elif args.stage == "mc-select":
        mc_select()
    else:
        formal_submit()


if __name__ == "__main__":
    main()
