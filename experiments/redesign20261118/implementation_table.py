"""A7 implementation/capacity tables from frozen normal-fit metadata only.

No checkpoint, feature, prediction or label array is deserialized. This consumer
authenticates saved configs/fit receipts and sources; it does not replace the
controller's checkpoint-byte, calibration or attack-inference barriers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .inference_control import matrix

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ("id", "family", "input", "mask", "access", "seed")
SEEDS = {2021, 3021, 4021}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def resolved(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def write_csv(path, rows):
    require(bool(rows), f"Empty implementation table: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def official_identities(path, consumed):
    """Join the six frozen origins; never open native metrics or replay arrays."""
    path = resolved(path); frozen = read(path); consumed[str(path)] = sha(path)
    require(frozen.get("kind") == "mixed_origin_official_swat_freeze" and
            frozen.get("allow_attack_evaluation") is True, "Official identities are not frozen")
    rows = frozen["fits"]
    expected = {(profile, seed) for profile in ("score", "label") for seed in SEEDS}
    require(len(rows) == 6 and {(row["profile"], row["seed"]) for row in rows} == expected,
            "Official registry must contain exactly six profile/seed identities")
    require(len({str(resolved(row["path"])) for row in rows}) == 6, "Official fit paths are not distinct")
    output = []
    for row in rows:
        historical = row["seed"] == 2021
        origin = "historical_already_observed" if historical else "fresh_current_campaign"
        require(row["origin"] == origin, "Historical/fresh official origin was relabeled")
        receipt_path = resolved(row["admission_path"] if historical else Path(row["path"]) / "fit.json")
        expected_sha = row["admission_sha256"] if historical else row["fit_sha256"]
        require(sha(receipt_path) == expected_sha, "Official identity receipt changed")
        consumed[str(receipt_path)] = expected_sha
        output.append({key: row[key] for key in ("profile", "seed", "origin", "mode", "checkpoint_sha256", "scaler_sha256", "rng_sha256")} |
                      dict(path=str(resolved(row["path"])), identity_receipt=str(receipt_path),
                           identity_receipt_sha256=expected_sha, official_freeze_sha256=sha(path),
                           runtime_identity=canonical(frozen["runtime"]), independent_normal_calibration=False,
                           numerical_replay_verdict="not read by this metadata consumer"))
    return output


def build(checkpoint_freeze, out, official_freeze=None):
    freeze_path, out = resolved(checkpoint_freeze), resolved(out)
    require(not out.exists(), "Output exists; preserve it and use a fresh directory")
    frozen = read(freeze_path)
    require(frozen.get("status") == "FROZEN" and frozen.get("block") == "all", "A7 requires the frozen complete main30 registry")
    identity = lambda row: tuple(row[key] for key in IDENTITY)
    require(len(frozen["fits"]) == 30 and {identity(row) for row in frozen["fits"]} == {identity(row) for row in matrix()},
            "Incomplete or unexpected main30 identities")
    authenticated = {str(resolved(path)): expected for path, expected in frozen["input_sha256"].items()}
    consumed = {str(freeze_path): sha(freeze_path)}
    source_rows = []
    for path, expected in frozen["source_sha256"].items():
        path = resolved(path)
        require(path.is_file() and sha(path) == expected, f"Frozen source changed: {path}")
        consumed[str(path)] = expected
        source_rows.append(dict(source_commit=frozen["source_commit"], path=str(path), sha256=expected))

    def bound(path):
        path = resolved(path); expected = authenticated.get(str(path))
        require(expected is not None and sha(path) == expected, f"Normal metadata absent/changed in freeze: {path}")
        consumed[str(path)] = expected
        return read(path)

    common = frozen["common"]
    fits, grouped = [], {}
    for entry in frozen["fits"]:
        folder = resolved(entry["fit_dir"])
        fit, config, status = (bound(folder / name) for name in ("fit.json", "config.json", "status.json"))
        require(status.get("status") == "COMPLETED" and status["updates"] == common["updates"], "Formal fit is incomplete")
        require(fit["normal_only"] is True and fit["attack_arrays_read"] is False, "Fit is not normal-only")
        family = "main" if fit["family"] == "mask" else fit["family"]
        require(family == entry["family"] and all(fit[key] == entry[key] for key in ("input", "mask", "access", "seed")),
                "Fit/cell identity differs")
        contract, effective = fit["contract"], config["effective_model"]
        require(all(config.get(key) == value for key, value in contract.items()), "Saved configuration differs from fit contract")
        require(contract["data_manifest_sha256"] == common["data_manifest_sha256"] and
                contract["batch_size"] == common["batch_size"] and fit["updates"] == common["updates"], "Common fit settings differ")
        require(contract["validation_draws"] == 8 and contract["validation_every"] == 200, "Validation contract differs")
        require(all(effective.get(key) == value for key, value in contract["model_config"].items()), "Effective/base model settings differ")
        require(effective["seq_len"] == common["length"] == fit["length"] and effective["target_count"] == 15
                and effective["n_vars"] == (29 if entry["input"] == "B" else 32)
                and effective["mask_mode"] == entry["mask"] and effective["access"] == entry["access"], "Effective model identity differs")
        require(isinstance(fit["parameters"], int) and fit["parameters"] > 0 and config["parameters"] == fit["parameters"], "Parameter receipt differs")
        source = contract["source_sha256"]
        for name, expected in source.items():
            require(frozen["source_sha256"].get(str(ROOT / "experiments/redesign20261118" / name)) == expected,
                    f"Fit source differs from checkpoint freeze: {name}")
        checkpoints = entry["checkpoints"]
        require(set(checkpoints) == {"best", "terminal"} and checkpoints["best"]["update"] == fit["best_update"]
                and checkpoints["terminal"]["update"] == common["updates"], "Selected/terminal update differs")
        require(checkpoints["best"]["checkpoint_sha256"] == fit["best_checkpoint_sha256"] and
                checkpoints["terminal"]["checkpoint_sha256"] == fit["final_checkpoint_sha256"], "Selected/terminal hash differs")
        row = {key: entry[key] for key in IDENTITY} | dict(parameters=fit["parameters"],
            best_update=fit["best_update"], terminal_update=common["updates"],
            best_checkpoint_sha256=checkpoints["best"]["checkpoint_sha256"],
            terminal_checkpoint_sha256=checkpoints["terminal"]["checkpoint_sha256"],
            config_sha256=sha(folder / "config.json"), fit_sha256=sha(folder / "fit.json"),
            source_commit=frozen["source_commit"], source_sha256=canonical(source),
            data_manifest_sha256=common["data_manifest_sha256"], fit_directory=str(folder))
        fits.append(row)
        key = tuple(entry[name] for name in ("family", "input", "mask", "access"))
        grouped.setdefault(key, []).append((row, config))

    methods, settings = [], []
    for key, values in sorted(grouped.items()):
        require(len(values) == 3 and {row["seed"] for row, _ in values} == SEEDS, "Incomplete capacity replicates")
        require(len({row["parameters"] for row, _ in values}) == 1 and
                len({canonical(config["effective_model"]) for _, config in values}) == 1, "Seed-dependent capacity/configuration")
        config = values[0][1]; effective = config["effective_model"]
        method = dict(zip(("family", "input", "mask", "access"), key))
        method.update(parameters=values[0][0]["parameters"], seeds="2021;3021;4021", length=common["length"],
            batch_size=common["batch_size"], terminal_updates=common["updates"], inference_draws=common["draws"],
            validation_draws=config["validation_draws"], validation_every=config["validation_every"],
            optimizer=config["optimizer"], validation_aggregation=config["validation_aggregation"],
            source_commit=frozen["source_commit"], data_manifest_sha256=common["data_manifest_sha256"])
        for name in ("n_vars", "target_count", "d_model", "cf_dim", "d_ff", "e_layers", "n_heads", "head_dim",
                     "patch_size", "patch_stride", "patch_count", "dropout", "head_dropout", "head_dropout_effective"):
            method[name] = effective[name]
        methods.append(method)
        for name, value in sorted(effective.items()):
            settings.append({key: method[key] for key in ("family", "input", "mask", "access")} |
                            dict(setting=name, saved_effective_value=canonical(value)))
    for family in ("main", "access"):
        for view in ("B", "controller", "copy"):
            group = [row for row in methods if row["family"] == family and row["input"] == view]
            if group:
                require(len({row["parameters"] for row in group}) == 1, "Paired mask/access capacity differs")
    official = official_identities(official_freeze, consumed) if official_freeze else []
    out.mkdir(parents=True)
    for name, rows in (("a7_methods", methods), ("a7_fit_identities", fits), ("a7_effective_settings", settings),
                       ("a7_source_identities", source_rows)):
        write_csv(out / f"{name}.csv", rows)
    if official:
        write_csv(out / "a7_official_identities.csv", official)
    links = {"paper/code contract": ROOT / "docs/collaboration/CATCH_PAPER_CODE_CONTRACT_2026-11-17.md",
             "study protocol": ROOT / "experiments/redesign20261118/PROTOCOL.md",
             "official archive policy": ROOT / "experiments/redesign20261118/HISTORICAL_OFFICIAL_PROTOCOL.md"}
    lines = ["# A7: implementation and capacity\n",
        "CATCH-based study model. Values below come from the frozen normal-fit receipts; no result selects a row.\n",
        "| Family | Input | Mask | Access | C | L | Patch/stride | Parameters | Batch | U | Inference draws |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in methods:
        lines.append("| " + " | ".join(str(row[key]) for key in ("family", "input", "mask", "access", "n_vars", "length")) +
                     f" | {row['patch_size']}/{row['patch_stride']} | {row['parameters']} | {row['batch_size']} | {row['terminal_updates']} | {row['inference_draws']} |")
    lines += ["", "Each row has seeds2021/3021/4021. The fit ledger retains both checkpoint hashes and updates. "
        "Parameter counts are saved totals, not FLOPs or latency; per-fit time, normal MSE and GPU allocation belong to comparison_tables.py.\n",
        "a7_effective_settings.csv preserves every saved effective setting, including configured versus effective head dropout, "
        "RevIN, omitted released modules, sampler coupling, diagonal and gate. It does not reinterpret unused settings as active operations.\n",
        "Paper/released-code differences, numerical runtime adaptations, and study method choices remain separate in " +
        ", ".join(f"[{label}]({path})" for label, path in links.items()) + ".\n",
        "Formal execution retains physical-window training batch32, validation outer32/model-example cap32, "
        "and prediction model-example cap32. No batching wrapper is adopted. "
        "This table reports saved fit settings; a separate normal-only batching benchmark does not change that policy.\n",
        "The optional official ledger lists the two admitted historical2021 identities and four fresh3021/4021 identities. "
        "It makes no new numerical replay claim and excludes superseded duplicate attempts.\n",
        f"Source commit: `{frozen['source_commit']}`. Prepared manifest: `{common['data_manifest_sha256']}`.\n"]
    (out / "A7.md").write_text("\n".join(lines))
    receipt = dict(status="COMPLETED", scope="frozen_implementation_metadata", main_fits=len(fits), main_method_cells=len(methods),
        official_identities=len(official), actual_arrays_read=False, models_loaded=False, checkpoint_bytes_rechecked=False,
        source_sha256=sha(__file__), input_sha256=consumed,
        artifacts=[dict(path=str(path), sha256=sha(path)) for path in sorted(out.iterdir())])
    write(out / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-freeze", type=Path, required=True)
    parser.add_argument("--official-freeze", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.checkpoint_freeze, args.out, args.official_freeze)


if __name__ == "__main__":
    main()
