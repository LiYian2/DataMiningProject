"""Authenticated saved-score decomposition and complete stored training audits.

Read-only consumer of a completed inference/all package. No model, training,
prediction, labels or event segmentation is executed. Freeze this source before
opening real prediction components; analytic fixtures exercise the same consumer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .inference_control import matrix
from .evaluate import offline_schedule

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
IDENTITY = ("id", "family", "input", "mask", "access", "seed")
RECORDS = (("train1", "calibration", "normal_calibration"), ("train2", "calibration", "normal_calibration"),
           ("train3", "evaluation", "normal_heldout"), ("train4", "evaluation", "normal_heldout"),
           ("test1", "evaluation", "attack_record"), ("test2", "evaluation", "attack_record"))
COMPONENTS = ("energy", "mean_error_energy", "prediction_variance")
# Exactly the saved-float32 check in normal_acceptance.check_components, not the
# tighter inference.predict_windows check performed before casting to float32.
DECOMPOSITION_RTOL, DECOMPOSITION_ATOL = 5e-7, 1e-7
MASK_METRICS = ("off_diagonal_density", "row_degree_min", "row_degree_mean", "row_degree_max",
                "across_patch_mask_std", "blocked_attention_max", "attention_row_sum_error")
GRADIENT_METRICS = ("backbone_gradient_norm", "mask_gradient_norm")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def require_not_fixture(value):
    require(value.get("data_origin") not in ("synthetic_fixture", "fixture")
            and value.get("test_fixture") is not True and value.get("synthetic_fixture") is not True,
            "Tagged synthetic fixtures cannot enter experiment diagnostics")


def source_freeze():
    paths = [HERE / name for name in ("diagnostics_summary.py", "diagnostics_checks.py")]
    relative = [str(path.relative_to(ROOT)) for path in paths]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *relative], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL)
    require(subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *relative], cwd=ROOT).returncode == 0,
            "Commit the diagnostic consumer and checks before reading prediction arrays")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return dict(commit=commit, sha256={str(path): sha(path) for path in paths})


class Package:
    def __init__(self, path):
        self.path = resolve(path); value = read(self.path); require_not_fixture(value)
        require(value.get("status") == "COMPLETED" and value.get("scope") == "industrial_inference_evaluation"
                and value.get("block") == "all" and value.get("formal_fits") == 30,
                "A completed inference/all main30 package is required")
        self.members, self.checked = {}, {str(self.path): sha(self.path)}
        for row in value.get("artifacts", []):
            name = str(resolve(row["path"])); expected = row["sha256"]
            require(name not in self.members, "Duplicate package artifact")
            require(isinstance(expected, str) and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected), "Invalid artifact SHA256")
            self.members[name] = expected
        require(bool(self.members), "Package artifact inventory is empty")

    def member(self, path, expected=None):
        path = resolve(path); registered = self.members.get(str(path))
        require(registered is not None and path.is_file(), f"Artifact missing from completed package: {path}")
        require(expected is None or expected == registered, f"Owning receipt SHA differs from package: {path}")
        require(sha(path) == registered, f"Artifact SHA changed: {path}")
        self.checked[str(path)] = registered
        return path

    def json(self, path, expected=None):
        value = read(self.member(path, expected)); require_not_fixture(value)
        return value


def exact_cells(rows, label):
    identity = lambda row: tuple(row[key] for key in IDENTITY)
    require(len(rows) == 30 and {identity(row) for row in rows} == {identity(row) for row in matrix()},
            f"Incomplete or unexpected {label} main30 identities")


def component_summary(values):
    require(set(COMPONENTS) <= set(values), "Saved prediction components missing")
    arrays = [np.asarray(values[name]) for name in COMPONENTS]
    shape = arrays[0].shape
    require(len(shape) == 2 and shape[0] > 0 and shape[1] == 15, "Expected nonempty point by T15 components")
    for name, array in zip(COMPONENTS, arrays):
        require(array.shape == shape and array.dtype == np.float32 and np.isfinite(array).all() and (array >= 0).all(),
                f"Invalid saved float32 component: {name}")
    energy, mean_error, variance = (array.astype(np.float64) for array in arrays)
    reconstructed = mean_error + variance
    difference = np.abs(energy - reconstructed)
    tolerance = DECOMPOSITION_ATOL + DECOMPOSITION_RTOL * np.abs(reconstructed)
    require(np.all(difference <= tolerance), "Saved-float32 TIME decomposition exceeds the frozen tolerance")
    total = float(energy.sum(dtype=np.float64)); total_variance = float(variance.sum(dtype=np.float64))
    return dict(points=shape[0], targets=shape[1], scalar_components=int(energy.size),
        time_energy_mean=float(energy.mean(dtype=np.float64)), mean_error_energy_mean=float(mean_error.mean(dtype=np.float64)),
        prediction_variance_mean=float(variance.mean(dtype=np.float64)),
        variance_fraction=total_variance / total if total > 0 else None,
        variance_fraction_status="defined" if total > 0 else "NA_zero_total_energy",
        decomposition_mean_difference=float(energy.mean(dtype=np.float64) - reconstructed.mean(dtype=np.float64)),
        decomposition_max_abs=float(difference.max()), decomposition_max_scaled=float((difference / tolerance).max()),
        decomposition_rtol=DECOMPOSITION_RTOL, decomposition_atol=DECOMPOSITION_ATOL,
        variance_convention="population across fixed inference draws; denominator draws",
        fraction_convention="sum(prediction_variance)/sum(TIME); ratio of totals, not mean pointwise ratio")


def history_rows(fit, history, identity):
    updates = fit["updates"]; interval = fit["contract"]["validation_every"]
    require(interval == 200 and [row["update"] for row in history] == list(range(interval, updates + 1, interval)),
            "Incomplete stored training-audit trajectory")
    require(all(math.isfinite(row["validation_mse"]) and
                all(math.isfinite(row["validation_by_record"][record]) for record in ("train1", "train2"))
                for row in history), "Nonfinite normal validation history")
    winner = min(history, key=lambda row: (row["validation_mse"], row["update"]))
    require(winner["update"] == fit["best_update"] and winner["validation_mse"] == fit["best_validation_mse"], "Normal checkpoint selection differs")
    rows = []
    for record in history:
        update = record["update"]; start = update - interval + 1
        means = record["train_mean"]
        require(set((*MASK_METRICS, *GRADIENT_METRICS)) <= set(means), "Stored mask/gradient audit metrics missing")
        require(all(isinstance(value, (float, int)) and math.isfinite(value) for value in means.values()), "Nonfinite stored training audit")
        require(0 <= means["off_diagonal_density"] <= 1 and 0 <= means["across_patch_mask_std"] <= .5,
                "Invalid sampled graph density/patch standard deviation")
        width = 29 if identity["input"] == "B" else 32
        require(1 <= means["row_degree_min"] <= means["row_degree_mean"] <= means["row_degree_max"] <= width,
                "Invalid sampled row-degree audit")
        require(all(means[name] >= 0 for name in GRADIENT_METRICS), "Negative gradient norm")
        audit_updates = ([1] if start == 1 else []) + [update]
        row = {**identity, "update": update, "interval_start_update": start, "interval_steps": interval,
            "epoch": record["epoch"], "samples": record["samples"], "validation_mse": record["validation_mse"],
            "validation_mse_train1": record["validation_by_record"]["train1"],
            "validation_mse_train2": record["validation_by_record"]["train2"],
            "selected_best_update": fit["best_update"], "is_selected_best": update == fit["best_update"],
            "is_terminal": update == updates, "sampled_mask_minibatches": len(audit_updates),
            "sampled_mask_audit_updates": ";".join(map(str, audit_updates)),
            "mask_statistic_scope": "mean of sparse audited training-minibatch statistics before their optimizer steps",
            "row_degree_convention": "includes the fixed self edge; min/max are means of audited minibatch extrema",
            "gradient_norm_scope": "arithmetic mean over all training steps in this interval",
            "checkpoint_weight_state": "after the optimizer step at update",
            "audit_is_saved_checkpoint_forward": False, "full_validation_graph_estimate": False}
        row.update({f"train_mean_{name}": value for name, value in sorted(means.items())})
        rows.append(row)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def build(package_receipt, out):
    gate = Package(package_receipt); package = gate.path.parent; out = resolve(out)
    require(not out.exists(), "Output exists; preserve it and use a fresh directory")
    implementation = source_freeze()
    frozen = gate.json(package / "checkpoint_freeze.json")
    require(frozen["status"] == "FROZEN" and frozen["block"] == "all", "Checkpoint freeze is not main30")
    exact_cells(frozen["fits"], "frozen fit")
    common = frozen["common"]; require(common["draws"] in (8, 16), "Unexpected frozen inference draw count")
    manifest = gate.json(Path(frozen["data_dir"]) / "manifest.json", common["data_manifest_sha256"])
    require(len(manifest["targets"]) == 15, "Target manifest is not T15")
    source = {}
    for name in ("model.py", "train.py", "data.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py"):
        path = str(HERE / name); expected = frozen["source_sha256"][path]
        gate.member(path, expected); source[name] = expected
    attack_freeze = gate.member(package / "attack_freeze.json")
    expected_support = {}
    for record, split, _ in RECORDS:
        segments = manifest["records"][record]["splits"][split]["segments"]
        schedule = offline_schedule(segments, common["length"])
        require(bool(schedule), "Offline support has no full window")
        expected_support[record, split] = (
            np.concatenate([np.arange(row["emit_start"], row["emit_end_exclusive"], dtype=np.int64) for row in schedule]),
            np.concatenate([np.full(row["n_emitted"], row["available_at"], dtype=np.int64) for row in schedule]))
    fitted, trajectory, checkpoint_audits = {}, [], []
    for entry in frozen["fits"]:
        folder = Path(entry["fit_dir"])
        fit = gate.json(folder / "fit.json", frozen["input_sha256"][str(folder / "fit.json")])
        history = read(gate.member(folder / "history.json", frozen["input_sha256"][str(folder / "history.json")]))
        status = gate.json(folder / "status.json", frozen["input_sha256"][str(folder / "status.json")])
        require(status["status"] == "COMPLETED" and status["updates"] == fit["updates"] == common["updates"], "Unfinished formal fit")
        require(fit["normal_only"] is True and fit["attack_arrays_read"] is False, "Training diagnostics are not normal-only")
        require(("main" if fit["family"] == "mask" else fit["family"]) == entry["family"]
                and fit["length"] == common["length"], "Formal family/length differs")
        require(all(fit[key] == entry[key] for key in ("input", "mask", "access", "seed")), "Formal fit identity differs")
        require(fit["contract"]["data_manifest_sha256"] == common["data_manifest_sha256"] and
                all(source[name] == value for name, value in fit["contract"]["source_sha256"].items()), "Fit source/data contract differs")
        identity = {key: entry[key] for key in IDENTITY}
        rows = history_rows(fit, history, identity); trajectory.extend(rows)
        for choice, prefix in (("best", "best"), ("terminal", "final")):
            checkpoint = entry["checkpoints"][choice]
            update = fit["best_update"] if choice == "best" else common["updates"]
            require(checkpoint["update"] == update and checkpoint["checkpoint_sha256"] == fit[f"{prefix}_checkpoint_sha256"], "Checkpoint/audit identity differs")
            checkpoint_audits.append({**next(row for row in rows if row["update"] == update),
                "checkpoint_choice": choice, "checkpoint_sha256": checkpoint["checkpoint_sha256"]})
        fitted[entry["id"]] = entry
    requests = []
    for choice in ("best", "terminal"):
        catalog_path = package / f"catalog-{choice}.json"
        catalog = gate.json(catalog_path, frozen["catalogs_sha256"][str(catalog_path)])
        exact_cells(catalog["candidates"], f"{choice} catalog")
        require(catalog["checkpoint_choice"] == choice and catalog["length"] == common["length"], "Catalog choice/length differs")
        for candidate in catalog["candidates"]:
            checkpoint = fitted[candidate["id"]]["checkpoints"][choice]
            require(candidate["checkpoint_choice"] == choice and candidate["checkpoint_sha256"] == checkpoint["checkpoint_sha256"], "Catalog checkpoint differs")
            folder = Path(candidate["prediction_dir"])
            for record, split, population in RECORDS:
                prediction = gate.json(folder / f"{record}_{split}_prediction_manifest.json")
                require(prediction["status"] == "COMPLETED" and prediction["label_arrays_read"] is False, "Prediction receipt incomplete")
                contract = prediction["contract"]
                expected = dict(record=record, split=split, checkpoint_sha256=checkpoint["checkpoint_sha256"],
                    seed=candidate["seed"], input=candidate["input"], mask=candidate["mask"], access=candidate["access"],
                    length=common["length"], draws=common["draws"], data_manifest_sha256=common["data_manifest_sha256"],
                    input_sha256={f"{record}/{name}":manifest["array_sha256"][f"{record}/{name}"]
                                  for name in (f"{candidate['input']}.npy", "timestamps.npy")},
                    freeze_sha256=sha(attack_freeze if record.startswith("test") else package / "checkpoint_freeze.json"),
                    source_sha256={name:source[name] for name in ("model.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py")})
                require(all(contract.get(key) == value for key, value in expected.items()), "Prediction contract differs from frozen cell")
                modes = {"offline", *[f"R{r}" for r in (128, common["length"]) ]}
                require(set(contract["modes"]) == modes and len(contract["modes"]) == len(modes)
                        and len(prediction["artifacts"]) == len(modes)
                        and {row["mode"] for row in prediction["artifacts"]} == modes, "Prediction modes incomplete")
                require(prediction["diagnostics"]["R_equals_L_replay"]["exact_on_common_support"] is True, "Native R=L replay failed")
                artifact, = [row for row in prediction["artifacts"] if row["mode"] == "offline"]
                require(artifact["path"] == f"{record}_{split}_offline.npz", "Offline artifact path differs")
                path = gate.member(folder / artifact["path"], artifact["sha256"])
                requests.append({**{key:candidate[key] for key in IDENTITY}, "checkpoint_choice":choice,
                    "checkpoint_update":checkpoint["update"], "checkpoint_sha256":checkpoint["checkpoint_sha256"],
                    "record":record, "split":split, "population":population, "inference_draws":common["draws"],
                    "score_form":"TIME", "aggregation":"equal weight per emitted point and target within this record",
                    "attack_label_segmentation":False, "prediction_path":str(path), "prediction_sha256":artifact["sha256"],
                    "manifest_points":artifact["points"]})
    # All30 fits, both catalogs and all360 native offline products are present
    # and SHA-authenticated before the first saved component array is opened.
    require(len(requests) == 360 and len(checkpoint_audits) == 60, "Diagnostic population incomplete")
    decomposition, cache = [], {}
    for request in requests:
        path = request["prediction_path"]; support = expected_support[request["record"], request["split"]]
        if path not in cache:
            with np.load(path, allow_pickle=False) as values:
                index, available = values["row_index"], values["available_at"]
                require(index.dtype == np.int64 and available.dtype == np.int64
                        and np.array_equal(index, support[0]) and np.array_equal(available, support[1]),
                        "Incomplete or changed offline point/availability support")
                summary = component_summary(values)
                require(summary["points"] == len(index), "Prediction component/support lengths differ")
            cache[path] = summary
        require(cache[path]["points"] == request["manifest_points"], "Prediction manifest/support lengths differ")
        decomposition.append({**request, **cache[path]})
    out.mkdir(parents=True)
    for name, rows in (("offline_score_decomposition", decomposition), ("normal_training_history", trajectory),
                       ("checkpoint_training_audits", checkpoint_audits)):
        write_csv(out / f"{name}.csv", rows)
    (out / "README.md").write_text(
        "# Saved-score and training diagnostics\n\n"
        "Each of30 fits retains both selected-best/terminal choices and all six records. Train1/2 are normal calibration, "
        "train3/4 normal heldout, and test1/2 whole attack records, which also contain normal points; no labels are loaded or segmented. "
        "There is no cross-record or cross-seed performance selection.\n\n"
        "TIME is the mean squared error over draws. Its saved decomposition is squared error of the mean prediction plus "
        "population prediction variance (denominator D). Variance fraction is the ratio of summed components, not the mean "
        "of pointwise ratios; zero total TIME is NA. More draws stabilize estimates and do not remove the stochastic variance "
        "term from expected squared error. Saved-float32 identity uses rtol5e-7/atol1e-7 from normal_acceptance.py; "
        "the tighter internal float64 test precedes storage.\n\n"
        "The full stored history is retained. Mask density, row degrees and patch standard deviation describe sparse sampled "
        "training minibatches: update1 and200 in the first interval, then its ending update in each later interval. "
        "Gradient norms and training loss are interval means over every training step. Degrees include the fixed self edge; "
        "reported min/max average minibatch extrema. These forwards precede their optimizer steps; the named checkpoint "
        "contains post-step weights. A best/terminal-associated row is not a forward of that saved checkpoint and is not "
        "a full-normal-validation graph estimate. Validation MSE remains the separate full fixed-window, equal-run estimate.\n")
    result = dict(status="COMPLETED", scope="saved_components_and_normal_training_audits", source=implementation,
        package_receipt_sha256=sha(gate.path), data_manifest_sha256=common["data_manifest_sha256"],
        input_sha256=gate.checked, fit_count=30, choices=["best", "terminal"],
        decomposition_rows=len(decomposition), history_rows=len(trajectory), checkpoint_audit_rows=len(checkpoint_audits),
        label_arrays_read=False, models_loaded=False, new_inference=False, new_training=False,
        decomposition_tolerance=dict(rtol=DECOMPOSITION_RTOL, atol=DECOMPOSITION_ATOL),
        artifacts=[dict(path=str(path), sha256=sha(path)) for path in sorted(out.iterdir())])
    (out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); build(args.package_receipt, args.out)


if __name__ == "__main__": main()
