"""Frozen secondary-prior stages; no task submits until the main package is complete.

Run as a module. Physical pilots -> physical-select -> generic pilots -> freeze
-> nine formal fits -> formal-audit. Selectors use normal MSE/density only.
"""
from __future__ import annotations
import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

from . import campaign
from .physical import design, STRENGTHS, GENERIC_FACTORS, PILOT_UPDATES

HERE = Path(__file__).resolve().parent
ROOT, OUT = campaign.ROOT, campaign.OUT
SECONDARY = OUT / "secondary"
SELECTION = SECONDARY / "selection"
PILOT_SEED = 9001
VARIANTS = ("physical", "shuffled", "generic")
SOURCES = ("secondary_control.py", "physical.py", "prior_train.py", "PHYSICAL_PROTOCOL.md",
           "model.py", "train.py", "inference.py", "data.py", "campaign.py", "job.py")
MISMATCH_LIMIT = Decimal("0.005")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_once(path, value):
    path = Path(path)
    if path.exists():
        require(campaign.read(path) == value, f"immutable stage receipt differs: {path}")
    else:
        campaign.write(path, value)
    return value


def number(value, name, *, probability=False):
    require(not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value),
            f"{name} must be a finite number")
    require(0 <= value <= 1 if probability else value >= 0, f"invalid {name}")
    return float(value)


def select_physical(candidates):
    """Fixed three-strength grid; exact normal-MSE ties choose smaller strength."""
    require(len(candidates) == len(STRENGTHS), "three physical pilots are required")
    require({row["strength"] for row in candidates} == set(STRENGTHS), "physical strength grid differs")
    for row in candidates:
        number(row["validation_mse"], "validation MSE")
        number(row["expected_offdiagonal_density"], "expected density", probability=True)
    return dict(min(candidates, key=lambda row: (row["validation_mse"], row["strength"])))


def select_generic(candidates, physical_strength, target_density):
    """Match all812-edge density; do not expand the predeclared factor grid."""
    require(physical_strength in STRENGTHS, "physical strength was not predeclared")
    require(len(candidates) == len(GENERIC_FACTORS), "five generic pilots are required")
    expected = {physical_strength * factor for factor in GENERIC_FACTORS}
    require({row["strength"] for row in candidates} == expected, "generic strength grid differs")
    number(target_density, "target density", probability=True)
    target = Decimal(str(target_density))
    scored = []
    for row in candidates:
        density = number(row["expected_offdiagonal_density"], "expected density", probability=True)
        number(row["validation_mse"], "validation MSE")
        mismatch = abs(Decimal(str(density)) - target)
        scored.append((mismatch, Decimal(str(row["strength"])), row))
    distance, _, selected = min(scored, key=lambda item: item[:2])
    return {**selected, "target_density": float(target_density),
            "absolute_density_mismatch": float(distance), "absolute_density_mismatch_decimal": str(distance),
            "density_matched": distance <= MISMATCH_LIMIT,
            "label": "density-matched generic sparsity" if distance <= MISMATCH_LIMIT else
                     "closest tested generic sparsity, density unmatched"}


def token(value):
    return format(value, ".12g").replace(".", "p").replace("-", "m").replace("+", "")


def physical_folder(strength):
    return SECONDARY / "pilots" / f"physical-lambda-{token(strength)}"


def generic_folder(factor):
    return SECONDARY / "pilots" / f"generic-factor-{token(factor)}"


def prior_command(folder, variant, strength, common, seed, updates):
    return [str(ROOT / ".venv/bin/python"), "-m", "experiments.redesign20261118.prior_train",
            "--data-dir", str(OUT / "prepared-v2"), "--out", str(folder),
            "--input", "B", "--mask", "frequency", "--access", "ordinary",
            "--length", str(common["length"]), "--updates", str(updates), "--seed", str(seed),
            "--batch-size", str(common["batch_size"]), "--threads", "2",
            "--variant", variant, "--strength", format(strength, ".12g")]


def checked_submit(name, gpu, command):
    ledger = OUT / "submissions" / f"{name}.json"
    if ledger.exists():
        old = campaign.read(ledger)
        require(old["command"] == command and str(old["gpu"]) == str(gpu),
                f"submission name belongs to another command: {name}")
    receipt = campaign.submit(name, gpu, command, threads=2)
    require(receipt["command"] == command, "submitted command differs from stage plan")
    return receipt


def artifact_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def package_barrier(path):
    path = artifact_path(path)
    receipt = campaign.read(path)
    require(receipt.get("status") == "COMPLETED", "main package is not complete")
    artifacts = receipt.get("artifacts")
    require(isinstance(artifacts, list) and artifacts, "main package receipt needs an artifact list")
    paths = []
    checked = []
    for row in artifacts:
        location = artifact_path(row["path"])
        require(location.is_file(), f"main-package artifact missing: {location}")
        actual = campaign.sha(location)
        require(actual == row["sha256"], f"main-package artifact changed: {location}")
        paths.append(str(location.resolve()))
        checked.append({"path": str(location.resolve()), "sha256": actual})
    require(len(set(paths)) == len(paths), "duplicate main-package artifacts")
    # Artifact bytes are hashed; performance values never enter stage selection.
    return {"path": str(path.resolve()), "sha256": campaign.sha(path), "artifacts": checked}


def common_settings():
    selections = {name: campaign.read(OUT / "selection" / f"{name}.json")
                  for name in ("window", "budget", "draws")}
    window, budget, draws = (selections[name] for name in ("window", "budget", "draws"))
    require(budget.get("chosen") is True, "common main budget has not been frozen")
    require(window["length"] in (256, 512, 2048), "unexpected main length")
    require(window["batch_size"] in (8, 16, 32), "unexpected common batch size")
    require(budget["updates"] in (2000, 4000, 8000), "unexpected common update budget")
    require(draws["draws"] in (8, 16), "common draw count has not been frozen")
    manifest_sha = campaign.sha(OUT / "prepared-v2/manifest.json")
    require(window["data_manifest_sha256"] == manifest_sha, "selected main data changed")
    return {"length": window["length"], "batch_size": window["batch_size"],
            "updates": budget["updates"], "draws": draws["draws"],
            "data_manifest_sha256": manifest_sha,
            "selection_sha256": {name: campaign.sha(OUT / "selection" / f"{name}.json") for name in selections}}


def checkpoint_path(folder, name):
    require(Path(name).name == name, "checkpoint must be a local filename")
    path = folder / name
    require(path.is_file(), f"checkpoint missing: {path}")
    return path


def completed_primary(folder, common, seed, updates, cell):
    fit, status = campaign.read(folder / "fit.json"), campaign.read(folder / "status.json")
    require(status.get("status") == "COMPLETED", f"main fit incomplete: {folder}")
    for key, expected in (("input", cell["input"]), ("mask", cell["mask"]), ("access", cell["access"]),
                          ("seed", seed), ("updates", updates), ("length", common["length"])):
        require(fit.get(key) == expected, f"main fit {key} differs: {folder}")
    require(fit.get("normal_only") is True and fit.get("attack_arrays_read") is False,
            "main reference must be a normal-only fit")
    contract = fit["contract"]
    require(contract["batch_size"] == common["batch_size"], "main reference batch differs")
    require(contract["data_manifest_sha256"] == common["data_manifest_sha256"], "main reference data differs")
    for name in ("model.py", "train.py", "inference.py", "data.py"):
        require(contract["source_sha256"][name] == campaign.sha(HERE / name), f"main source changed: {name}")
    path = checkpoint_path(folder, fit["best_checkpoint"])
    require(campaign.sha(path) == fit["best_checkpoint_sha256"], f"main checkpoint changed: {folder}")
    return {"path": str(folder), "fit": fit, "status": status,
            "fit_sha256": campaign.sha(folder / "fit.json"),
            "status_sha256": campaign.sha(folder / "status.json"),
            "checkpoint": str(path), "checkpoint_sha256": fit["best_checkpoint_sha256"]}


def main_fit_barrier(common):
    rows = []
    for seed in campaign.SEEDS:
        for cell in campaign.CELLS:
            folder = OUT / "fits" / f"{campaign.cell_id(cell)}-{seed}"
            receipt = completed_primary(folder, common, seed, common["updates"], cell)
            rows.append({"id": f"{campaign.cell_id(cell)}-{seed}", "seed": seed, "cell": cell,
                         **{key: receipt[key] for key in
                            ("path", "fit_sha256", "status_sha256", "checkpoint", "checkpoint_sha256")}})
    require(len(rows) == 30 and len({row["id"] for row in rows}) == 30, "exactly30 primary fits required")
    return rows


def gate_payload(main_package_receipt):
    common = common_settings()
    return {"schema_version": 1, "main_package": package_barrier(main_package_receipt),
            "main_fits": main_fit_barrier(common), "common": common,
            "source_sha256": {name: campaign.sha(HERE / name) for name in SOURCES},
            "scope": "eight normal-only pilots then nine prior fits; existing main references reused",
            "attack_performance_used_for_scope_or_selection": False}


def load_gate():
    path = SELECTION / "main-gate.json"
    gate = campaign.read(path)
    current = gate_payload(gate["main_package"]["path"])
    require(current == gate, "main package, selections, primary fits, or secondary source changed after gate")
    return gate


def no_prior_pilot(common):
    cell = {"input": "B", "mask": "frequency", "access": "ordinary"}
    return completed_primary(OUT / "pilots" / f"window-L{common['length']}",
                             common, PILOT_SEED, PILOT_UPDATES, cell)


def prior_receipt(folder, common, variant, strength, seed, updates, job_name, reference):
    filenames = ("fit.json", "status.json", "density.json", "prior.json", "config.json", "history.json")
    payloads = {name: campaign.read(folder / name) for name in filenames}
    fit, prior, density = (payloads[name] for name in ("fit.json", "prior.json", "density.json"))
    require(payloads["status.json"].get("status") == "COMPLETED", f"prior fit incomplete: {folder}")
    require(fit.get("family") == "physical" and fit.get("prior") == prior,
            "prior post-training receipt is incomplete")
    require(prior["variant"] == variant and prior["strength"] == strength, "prior identity differs")
    require(prior["design"] == design()[1], "edge design differs from frozen physical protocol")
    require(fit["validation_density"] == density, "fit and density receipts disagree")
    require(set(density["by_record"]) == {"train1", "train2"}, "density must cover both validation runs")
    expected_density = number(density["expected_offdiagonal_density"], "density", probability=True)
    per_record = [number(value, "per-record density", probability=True) for value in density["by_record"].values()]
    require(abs(expected_density - sum(per_record) / 2) < 1e-12, "density is not equal-run mean")
    for key, expected in (("input", "B"), ("mask", "frequency"), ("access", "ordinary"),
                          ("seed", seed), ("updates", updates), ("length", common["length"])):
        require(fit.get(key) == expected, f"prior {key} differs")
    require(fit["normal_only"] is True and fit["attack_arrays_read"] is False, "pilot is not normal-only")
    require(fit["contract"]["batch_size"] == common["batch_size"], "prior batch differs from main")
    require(fit["contract"]["data_manifest_sha256"] == common["data_manifest_sha256"], "prior data differs")
    for name in ("model.py", "train.py", "inference.py", "data.py", "prior_train.py", "physical.py"):
        require(fit["contract"]["source_sha256"][name] == campaign.sha(HERE / name), f"prior source differs: {name}")
    for key in ("initial_state_sha256", "order_target_chain_sha256"):
        require(fit[key] == reference["fit"][key], f"prior/unpenalized pairing differs: {key}")
    path = checkpoint_path(folder, fit["best_checkpoint"])
    require(campaign.sha(path) == fit["best_checkpoint_sha256"], "prior checkpoint changed")
    job_path = OUT / "jobs" / job_name / "receipt.json"
    job = campaign.read(job_path)
    require(job.get("status") == "COMPLETED" and job.get("exit_code") == 0, "prior job did not finish successfully")
    require(job.get("name") == job_name and job.get("command") ==
            prior_command(folder, variant, strength, common, seed, updates),
            "prior job receipt belongs to a different command")
    return {"path": str(folder), "variant": variant, "strength": strength, "seed": seed,
            "updates": updates, "validation_mse": number(fit["best_validation_mse"], "validation MSE"),
            "expected_offdiagonal_density": expected_density, "best_update": fit["best_update"],
            "checkpoint": str(path), "checkpoint_sha256": fit["best_checkpoint_sha256"],
            "receipts": payloads, "receipt_sha256": {name: campaign.sha(folder / name) for name in filenames},
            "job_receipt": job, "job_receipt_path": str(job_path), "job_receipt_sha256": campaign.sha(job_path)}


def physical_submit(main_package_receipt):
    require(main_package_receipt is not None, "physical-submit requires --main-package-receipt")
    gate = write_once(SELECTION / "main-gate.json", gate_payload(main_package_receipt))
    jobs = []
    for i, strength in enumerate(STRENGTHS):
        jobs.append(checked_submit(f"secondary-physical-pilot-lambda-{token(strength)}", i % 2,
            prior_command(physical_folder(strength), "physical", strength, gate["common"], PILOT_SEED, PILOT_UPDATES)))
    return write_once(SELECTION / "physical-submissions.json", jobs)


def physical_selection(gate):
    reference = no_prior_pilot(gate["common"])
    rows = [prior_receipt(physical_folder(strength), gate["common"], "physical", strength,
            PILOT_SEED, PILOT_UPDATES, f"secondary-physical-pilot-lambda-{token(strength)}", reference)
            for strength in STRENGTHS]
    selected = select_physical(rows)
    return {"normal_only": True, "main_gate_sha256": campaign.sha(SELECTION / "main-gate.json"),
            "criterion": "lowest normal validation target MSE; exact ties smaller strength",
            "selected_strength": selected["strength"], "selected_density": selected["expected_offdiagonal_density"],
            "selected_pilot": selected["path"], "candidates": rows, "unpenalized_pilot": reference}


def load_physical_selection(gate):
    saved = campaign.read(SELECTION / "physical.json")
    require(saved == physical_selection(gate), "physical selection or its evidence changed")
    return saved


def physical_select():
    return write_once(SELECTION / "physical.json", physical_selection(load_gate()))


def generic_submit():
    gate = load_gate()
    physical = load_physical_selection(gate)
    jobs = []
    for i, factor in enumerate(GENERIC_FACTORS):
        strength = physical["selected_strength"] * factor
        jobs.append(checked_submit(f"secondary-generic-pilot-factor-{token(factor)}", i % 2,
            prior_command(generic_folder(factor), "generic", strength, gate["common"], PILOT_SEED, PILOT_UPDATES)))
    return write_once(SELECTION / "generic-submissions.json", jobs)


def freeze():
    gate = load_gate()
    physical = load_physical_selection(gate)
    reference = no_prior_pilot(gate["common"])
    rows = []
    for factor in GENERIC_FACTORS:
        strength = physical["selected_strength"] * factor
        receipt = prior_receipt(generic_folder(factor), gate["common"], "generic", strength,
            PILOT_SEED, PILOT_UPDATES, f"secondary-generic-pilot-factor-{token(factor)}", reference)
        rows.append({"factor": factor, **receipt})
    selected = select_generic(rows, physical["selected_strength"], physical["selected_density"])
    generic = {"normal_only": True, "physical_selection_sha256": campaign.sha(SELECTION / "physical.json"),
               "criterion": "smallest absolute all812-edge expected-density mismatch; exact ties smaller strength",
               "distance_arithmetic": "exact Decimal arithmetic on recorded decimal density values",
               "grid_extended": False, "selected": selected, "candidates": rows}
    write_once(SELECTION / "generic.json", generic)
    strengths = {"physical": physical["selected_strength"], "shuffled": physical["selected_strength"],
                 "generic": selected["strength"]}
    matrices, edge_design = design()
    result = {"schema_version": 1, "normal_only": True, "common": gate["common"],
              "main_gate_sha256": campaign.sha(SELECTION / "main-gate.json"),
              "edge_design": edge_design,
              "edge_mask_sha256": {name: hashlib.sha256(matrix.astype("uint8").tobytes()).hexdigest()
                                   for name, matrix in matrices.items()},
              "source_sha256": gate["source_sha256"], "selected_strengths": strengths,
              "physical_selection": physical, "generic_selection": generic,
              "pilot_density_control_label": selected["label"],
              "pilot_density_matched": selected["density_matched"],
              "pilot_count": len(STRENGTHS) + len(GENERIC_FACTORS), "pilot_updates": PILOT_UPDATES,
              "formal_fit_count": len(VARIANTS) * len(campaign.SEEDS),
              "formal_seeds": list(campaign.SEEDS), "formal_no_prior_reused": True,
              "formal_density_matching_claim": "recheck per seed; pilot match is not a formal guarantee",
              "attack_performance_used_for_selection": False}
    return write_once(SELECTION / "freeze.json", result)


def load_freeze():
    frozen = campaign.read(SELECTION / "freeze.json")
    # Recompute the entire normal evidence freeze; immutable writes are no-ops.
    require(frozen == freeze(), "secondary freeze or pilot evidence changed")
    return frozen


def formal_submit():
    frozen = load_freeze()
    jobs = []
    for seed_index, seed in enumerate(campaign.SEEDS):
        for variant_index, variant in enumerate(VARIANTS):
            name = f"secondary-fit-{variant}-{seed}"
            folder = SECONDARY / "fits" / f"{variant}-{seed}"
            command = prior_command(folder, variant, frozen["selected_strengths"][variant],
                                    frozen["common"], seed, frozen["common"]["updates"])
            jobs.append(checked_submit(name, (seed_index + variant_index) % 2, command))
    require(len(jobs) == 9, "exactly nine secondary formal fits required")
    return write_once(SELECTION / "formal-submissions.json", jobs)


def formal_audit():
    frozen = load_freeze()
    rows, density_comparisons, references = [], [], []
    cell = {"input": "B", "mask": "frequency", "access": "ordinary"}
    for seed in campaign.SEEDS:
        reference = completed_primary(OUT / "fits" / f"main-B-frequency-{seed}",
            frozen["common"], seed, frozen["common"]["updates"], cell)
        references.append(reference)
        by_variant = {}
        for variant in VARIANTS:
            row = prior_receipt(SECONDARY / "fits" / f"{variant}-{seed}", frozen["common"],
                variant, frozen["selected_strengths"][variant], seed, frozen["common"]["updates"],
                f"secondary-fit-{variant}-{seed}", reference)
            rows.append(row)
            by_variant[variant] = row
        actual = abs(Decimal(str(by_variant["generic"]["expected_offdiagonal_density"])) -
                     Decimal(str(by_variant["physical"]["expected_offdiagonal_density"])))
        density_comparisons.append({"seed": seed,
            "physical_density": by_variant["physical"]["expected_offdiagonal_density"],
            "generic_density": by_variant["generic"]["expected_offdiagonal_density"],
            "absolute_density_mismatch": float(actual), "density_matched": actual <= MISMATCH_LIMIT,
            "label": "density-matched generic sparsity" if actual <= MISMATCH_LIMIT else
                     "closest tested generic sparsity, density unmatched"})
    return write_once(SELECTION / "formal-audit.json", {"status": "COMPLETED", "normal_only": True,
        "secondary_freeze_sha256": campaign.sha(SELECTION / "freeze.json"), "fits": rows,
        "unpenalized_references": references, "realized_density_by_seed": density_comparisons,
        "new_fits": 9, "reused_no_prior_fits": 3, "additional_hyperparameter_selection": False})


def self_test():
    rows = [{"strength": s, "validation_mse": v, "expected_offdiagonal_density": .5}
            for s, v in zip(STRENGTHS, (.3, .2, .2))]
    require(select_physical(rows)["strength"] == .005, "physical MSE/tie selection failed")
    require(select_physical(list(reversed(rows))) == select_physical(rows), "physical ordering affected selection")
    base = .005
    def generic(densities):
        return [{"strength": base * factor, "validation_mse": .2,
                 "expected_offdiagonal_density": density} for factor, density in zip(GENERIC_FACTORS, densities)]
    values = generic((.49, .51, .8, .2, .9))
    chosen = select_generic(values, base, .5)
    require(chosen["strength"] == base / 16 and chosen["density_matched"] is False,
            "generic exact-decimal tie or unmatched label failed")
    require(select_generic(list(reversed(values)), base, .5) == chosen, "generic ordering affected selection")
    boundary = select_generic(generic((.495, .6, .7, .8, .9)), base, .5)
    require(boundary["density_matched"] and boundary["absolute_density_mismatch_decimal"] == "0.005",
            "0.005 boundary must be matched")
    require(not select_generic(generic((.494999, .6, .7, .8, .9)), base, .5)["density_matched"],
            "strictly greater0.005 must be unmatched")
    for bad in ([*rows[:2]], [dict(row, validation_mse=float("nan")) for row in rows]):
        try:
            select_physical(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid physical candidates were accepted")
    try:
        select_generic(values[:-1], base, .5)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete generic grid accepted")
    command = prior_command(Path("/tmp/no-submission"), "physical", .005,
                            {"length": 512, "batch_size": 16}, 2021, 4000)
    require(command[command.index("--batch-size") + 1] == "16", "common batch was not propagated")
    require(command[command.index("--updates") + 1] == "4000", "common budget was not propagated")
    return {"status": "PASS", "selector_checks": 9, "command_checks": 2,
            "submissions_made": 0, "files_or_main_core_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("physical-submit", "physical-select", "generic-submit", "freeze",
                                         "formal-submit", "formal-audit", "self-test"))
    parser.add_argument("--main-package-receipt", type=Path)
    args = parser.parse_args()
    if args.stage == "physical-submit":
        result = physical_submit(args.main_package_receipt)
    else:
        result = {"physical-select": physical_select, "generic-submit": generic_submit,
                  "freeze": freeze, "formal-submit": formal_submit,
                  "formal-audit": formal_audit, "self-test": self_test}[args.stage]()
    if args.stage == "self-test":
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps({"stage": args.stage, "status": "COMPLETED",
                          "receipt_digest": digest(result)}, indent=2))


if __name__ == "__main__":
    main()
