"""Authenticate and replay the frozen equal-update synthetic study without training."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = ROOT / "experiments/issue4/evidence/synthetic-13911960"
VISIBILITY = ROOT / "experiments/target_visibility"
HISTORICAL_FREEZE = "bbbc6e6e905ace8e6e186bd8642218f802c046426c39ea6315ef55002659a0af"
REPLICATES = (141111, 142222, 143333)
CONDITIONS = ("positive", "negative", "mixed")
ARMS = ("visible_fixed", "hidden_fixed")
PHASE_ANGLES = (45, 180)
PHASE_DURATIONS = (32, 128)
PHASE_SEED_OFFSET = 64000000
SCORE_RTOL, SCORE_ATOL = 1e-5, 1e-6
BASELINE_RTOL, BASELINE_ATOL = 1e-10, 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def aliases(mapping):
    """Resolve archived sibling imports temporarily, preserving every frozen source file."""
    previous = {name: sys.modules.get(name) for name in mapping}
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_historical(neural=False):
    support = load_file("redesign_archived_visibility_support", VISIBILITY / "support.py")
    if not neural:
        return support, None, None
    with aliases({"support": support}):
        model = load_file("redesign_archived_visibility_neural", VISIBILITY / "neural.py")
        runtime = load_file("redesign_archived_visibility_runtime", VISIBILITY / "runtime.py")
    return support, model, runtime


def verify_archive(archive):
    archive = Path(archive)
    manifest = read(archive / "manifest.json")
    require(sha(archive / "manifest.json") == sha(REFERENCE / "manifest.json"), "Archive manifest differs from versioned evidence")
    require(read(archive / "status.json")["status"] == "COMPLETED", "Archive incomplete")
    require(manifest["fits"] == 18 and manifest["updates"] == 23040, "Wrong historical fitting budget")
    require(manifest["source_freeze_sha256"] == HISTORICAL_FREEZE, "Wrong historical source freeze")
    source_path = VISIBILITY / "FREEZE_neural.json"
    require(sha(source_path) == HISTORICAL_FREEZE, "Changed archived freeze file")
    source = read(source_path)["sha256"]
    for relative, expected in source.items():
        require(sha(ROOT / relative) == expected, f"Changed archived source: {relative}")
    # The equal-update adapter sits outside the earlier neural freeze; verify it
    # against the exact source commit named by the completed historical run.
    adapter = "experiments/issue4/synthetic.py"
    original = subprocess.check_output(["git", "-C", str(ROOT), "show", f'{manifest["source_commit"]}:{adapter}'])
    require(hashlib.sha256(original).hexdigest() == sha(ROOT / adapter), "Equal-update adapter changed")
    products = manifest["output_sha256"]
    for relative, expected in products.items():
        require(sha(archive / relative) == expected, f"Historical output SHA mismatch: {relative}")
    extra = {}
    for path in sorted(archive.rglob("*")):
        if path.is_file() and str(path.relative_to(archive)) not in products:
            relative = str(path.relative_to(archive))
            digest = sha(path)
            reference = REFERENCE / relative
            if reference.is_file():
                require(digest == sha(reference), f"Supplemental archive evidence differs: {relative}")
            extra[relative] = {"sha256": digest, "versioned_reference_checked": reference.is_file()}
    fits = []
    training = pd.read_csv(archive / "training.csv")
    require(len(training) == 18, "Historical training ledger lacks 18 fits")
    for rep in REPLICATES:
        for condition in CONDITIONS:
            paired = []
            for arm in ARMS:
                relative = f"fit-{rep}-{condition}-{arm}"
                fit = read(archive / relative / "manifest.json")
                require((fit["replicate"], fit["condition"], fit["arm"]) == (rep, condition, arm), "Fit identity mismatch")
                require(fit["updates"] == 1280 and fit["epochs"] == fit["selected_epoch"] == 80,
                        "Historical fit did not use terminal update 1280")
                require(fit["checkpoint_sha256"] == sha(archive / relative / "checkpoint.pt"), "Checkpoint digest differs")
                history = pd.read_csv(archive / relative / "history.csv")
                require(history.updates.tolist() == list(range(16, 1281, 16)), "Historical update trajectory differs")
                require(np.isclose(history.iloc[-1].validation_mse, fit["validation_mse"], rtol=1e-12, atol=1e-12),
                        "Terminal validation MSE differs")
                match = training[(training.replicate == rep) & (training.condition == condition) & (training.arm == arm)]
                require(len(match) == 1 and int(match.iloc[0].updates) == 1280, "Training ledger mismatch")
                order_hash = hashlib.sha256()
                for epoch in range(1, 81):
                    order_hash.update(np.random.default_rng(rep + epoch).permutation(1024).tobytes())
                require(order_hash.hexdigest() == fit["order_prefix_sha256"], "Training order seed schedule differs")
                fits.append(fit); paired.append(fit)
            for key in ("initial_state_sha256", "order_prefix_sha256"):
                require(paired[0][key] == paired[1][key], f"Historical arm pairing broken: {key}")
    return {"status": "PASSED", "archive": str(archive.resolve()), "manifest_sha256": sha(archive / "manifest.json"),
        "historical_source_freeze_sha256": HISTORICAL_FREEZE, "source_files_checked": len(source),
        "source_sha256": {**source, adapter: sha(ROOT / adapter)}, "outputs_checked": len(products),
        "output_sha256": products, "supplemental_files": extra, "fits": fits, "updates_per_fit": 1280}


def normal_data(support, rep, role, condition):
    n = support.CONFIG["neural"]
    return support.A2.make_normal(rep + n["split_offsets"][role], n["split_sizes"][role], condition).astype(np.float32)


def compare_values(label, actual, expected, rtol=SCORE_RTOL, atol=SCORE_ATOL, threshold=None):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, f"Replay shape/dtype mismatch: {label}")
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), f"Nonfinite replay: {label}")
    delta = np.abs(actual - expected)
    return {"key": label, "shape": list(actual.shape), "dtype": str(actual.dtype),
        "bit_exact": bool(np.array_equal(actual, expected)), "within_tolerance": bool(np.allclose(actual, expected, rtol=rtol, atol=atol)),
        "max_absolute_difference": float(delta.max(initial=0)), "rms_difference": float(np.sqrt(np.mean(delta ** 2))),
        "alarm_mismatches_at_archived_threshold": int(np.count_nonzero((actual > threshold) != (expected > threshold))) if threshold is not None else 0,
        "rtol": rtol, "atol": atol}


def regenerate_cell(support, archive, out, rep, condition, archived_hashes, statistics):
    cell = f"{rep}-{condition}"
    values = {role: normal_data(support, rep, role, condition) for role in ("fit", "validation", "calibration", "test")}
    hashes = {}
    for role in ("fit", "validation", "calibration"):
        key = f"{cell}/{role}"
        digest = support.array_sha(values[role])
        require(digest == archived_hashes[key], f"Generator replay SHA differs: {key}")
        hashes[key] = digest
    cases = {family: support.A2.alter(values["test"].astype(float), family).astype(np.float32)
             for family in support.A2.CONFIG["families"]}
    for family, case in cases.items():
        key = f"{cell}/{family}"; digest = support.array_sha(case)
        require(digest == archived_hashes[key], f"Perturbation replay SHA differs: {key}")
        hashes[key] = digest
    fit = values["fit"]
    recomputed = {"mean": fit.mean(axis=(0, 1), dtype=np.float32).tolist(),
        "stdev": np.sqrt(fit.var(axis=(0, 1), dtype=np.float32) + np.float32(1e-5)).tolist(),
        "windows": len(fit), "origin": "normal_fit_only", "eps": 1e-5}
    require(recomputed == statistics[cell], f"Normal fit statistics differ: {cell}")
    Baselines = support.a2_baselines()
    baseline = Baselines(fit.astype(float), condition)
    baseline.save(out / f"baseline-{cell}.npz")
    original = Baselines.load(archive / f"baseline-{cell}.npz", condition)
    require(set(baseline.state) == set(original.state), "Baseline state keys differ")
    checks = [compare_values(f"{cell}/baseline/{key}", value, original.state[key], BASELINE_RTOL, BASELINE_ATOL)
              for key, value in baseline.state.items()]
    require(all(row["within_tolerance"] for row in checks), f"Normal-only baseline reconstruction failed: {cell}")
    scores = {}
    for family, x in {"calibration": values["calibration"], **cases}.items():
        for method, score in baseline.score(x.astype(float)).items():
            scores[f"{family}/{method}/score"] = score
    return values, cases, hashes, baseline, checks, scores


def replay_model(support, neural, archive, rep, condition, arm, statistics):
    import torch
    model = neural.build(arm, rep, statistics)
    fit = read(archive / f"fit-{rep}-{condition}-{arm}/manifest.json")
    require(neural.state_hash(model) == fit["initial_state_sha256"], "Archived initial state no longer reconstructs")
    require(sum(parameter.numel() for parameter in model.parameters()) == fit["parameters"], "Parameter count differs")
    checkpoint = archive / f"fit-{rep}-{condition}-{arm}/checkpoint.pt"
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=support.CONFIG["device"]))
    return model, fit


def predict_forms(neural, model, x, rep):
    prediction, primary = neural.predict(model, x, rep + 500000)
    channels = neural.per_channel_scores(x, prediction)
    return prediction, {**primary, "pair_joint": channels["joint"][:, :2].mean(1)}


def metric_rows(support, cell_scores, limits, rep, condition):
    rows = []
    for key, values in cell_scores.items():
        family, method, form = key.split("/")
        if family == "calibration":
            continue
        clean = cell_scores[f"clean/{method}/{form}"]
        rows.append({"replicate": rep, "condition": condition, "method": method, "form": form, "family": family,
            **support.metrics(clean, values, limits[method][form], family in support.A2.CONFIG["anomalous_families"])})
    return rows


def compare_metrics(rows, original):
    key = ["replicate", "condition", "method", "form", "family"]
    actual = pd.DataFrame(rows).set_index(key).sort_index()
    expected = pd.read_csv(original).set_index(key).sort_index().loc[actual.index]
    require(actual.index.is_unique and expected.index.is_unique, "Duplicate metric rows")
    checks = []
    for column in ("ap", "alarm_count", "alarm_fraction", "clean_false_positives", "clean_fpr", "newly_alarming_count", "paired_score_change"):
        x = actual[column].to_numpy(dtype=float); y = expected[column].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        require(np.array_equal(np.isnan(x), np.isnan(y)), f"Metric missingness differs: {column}")
        checks.append({"metric": column, "rows": int(valid.sum()),
            "max_absolute_difference": float(np.max(np.abs(x[valid] - y[valid]), initial=0)),
            "within_tolerance": bool(np.allclose(x[valid], y[valid], rtol=SCORE_RTOL, atol=SCORE_ATOL))})
    return checks


def phase_perturbation(clean, generator, degrees, duration, seed):
    require(degrees in PHASE_ANGLES and duration in PHASE_DURATIONS, "Unfrozen phase perturbation")
    require(clean.shape[1:] == (128, 4), "Expected original four-channel 128-point windows")
    starts = np.random.default_rng(seed).integers(0, 129 - duration, size=len(clean), dtype=np.int64)
    spectrum = np.fft.rfft(clean.astype(np.float64), axis=1, norm="ortho")
    active = np.concatenate([generator.bins(band) for band in generator.CONFIG["bands"]])
    spectrum[:, active, 1] *= np.exp(1j * np.deg2rad(degrees))
    shifted = np.fft.irfft(spectrum, n=128, axis=1, norm="ortho")[:, :, 1].astype(np.float32)
    result = clean.copy()
    rows = np.arange(len(clean))[:, None]
    times = starts[:, None] + np.arange(duration)[None, :]
    result[rows, times, 1] = shifted[rows, times]
    return result, starts


def phase_panel(support, neural, archive, out, statistics, limits):
    folder = out / "local_phase"
    folder.mkdir()
    rows, hashes, construction = [], {}, []
    for rep in REPLICATES:
        for condition in CONDITIONS:
            cell = f"{rep}-{condition}"; clean = normal_data(support, rep, "test", condition)
            original = np.load(out / f"scores-{cell}.npz", allow_pickle=False)
            baseline = support.a2_baselines().load(archive / f"baseline-{cell}.npz", condition)
            cases, starts_by_duration = {}, {}
            for duration in PHASE_DURATIONS:
                seed = PHASE_SEED_OFFSET + rep + duration
                for angle in PHASE_ANGLES:
                    name = f"phase{angle}_duration{duration}"
                    candidate, starts = phase_perturbation(clean, support.A2, angle, duration, seed)
                    cases[name] = candidate; starts_by_duration[f"duration{duration}"] = starts
                    hashes[f"{cell}/{name}"] = support.array_sha(candidate)
                    fft_difference = float(np.max(np.abs(np.abs(np.fft.rfft(candidate.astype(float), axis=1)) -
                                                         np.abs(np.fft.rfft(clean.astype(float), axis=1)))))
                    equivalent = None
                    if angle == 180 and duration == 128:
                        flip = support.A2.alter(clean.astype(float), "relation_flip").astype(np.float32)
                        equivalent = float(np.max(np.abs(candidate - flip)))
                        require(equivalent <= 1e-5, "Full phase180 no longer matches archived sign flip")
                    construction.append({"replicate": rep, "condition": condition, "family": name,
                        "degrees": angle, "duration": duration, "start_seed": seed, "windows": len(clean),
                        "start_min": int(starts.min()), "start_max": int(starts.max()),
                        "max_fft_magnitude_change": fft_difference, "phase180_flip_max_difference": equivalent,
                        "global_spectrum_preservation_claimed": duration == 128})
            scores = {}
            for family, candidate in cases.items():
                for method, score in baseline.score(candidate.astype(float)).items():
                    scores[f"{family}/{method}/score"] = score
            for arm in ARMS:
                model, _ = replay_model(support, neural, archive, rep, condition, arm, statistics[cell])
                before = neural.state_hash(model)
                for family, candidate in cases.items():
                    prediction, forms = predict_forms(neural, model, candidate, rep)
                    hashes[f"{cell}/{family}/{arm}/prediction"] = support.array_sha(prediction)
                    for form, score in forms.items():
                        scores[f"{family}/{arm}/{form}"] = score
                require(neural.state_hash(model) == before, "Phase inference changed checkpoint state")
                del model
            for key, score in scores.items():
                family, method, form = key.split("/")
                clean_score = original[f"clean/{method}/{form}"]
                threshold = limits[cell][method][form]
                benign = [float(np.mean(original[f"{name}/{method}/{form}"] > threshold))
                          for name in support.A2.CONFIG["benign_families"]]
                rows.append({"replicate": rep, "condition": condition, "method": method, "form": form, "family": family,
                    **support.metrics(clean_score, score, threshold, True),
                    "max_original_benign_alarm_fraction": max(benign), "threshold_refit": False})
            np.savez_compressed(folder / f"scores-{cell}.npz", **scores)
            np.savez_compressed(folder / f"starts-{cell}.npz", **starts_by_duration)
            print(f"LOCAL_PHASE {cell}", flush=True)
    table(folder / "metrics.csv", rows); table(folder / "construction.csv", construction)
    write(folder / "data_prediction_sha256.json", hashes)
    table(folder / "summary.csv", support.summary(rows, ["condition", "method", "form", "family"]))
    phase_plot(pd.DataFrame(rows), folder)
    write(folder / "manifest.json", {"status": "COMPLETED", "angles": PHASE_ANGLES, "durations": PHASE_DURATIONS,
        "starts_seed": "64000000 + replicate + duration; same starts across phase angles, conditions and methods",
        "new_fits": 0, "normal_thresholds_reused": True, "separate_from_historical_replay": True,
        "output_sha256": {str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob("*")) if path.is_file()}})


def plot_results(metrics, validation, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    colors = {"visible_fixed": "#0072B2", "hidden_fixed": "#D55E00"}
    samples = []
    for position, condition in enumerate(CONDITIONS):
        for k, arm in enumerate(ARMS):
            select = metrics[(metrics.condition == condition) & (metrics.method == arm) & (metrics.form == "joint")]
            ap = select[select.family == "relation_flip"].sort_values("replicate").ap.to_numpy()
            normal = validation[(validation.condition == condition) & (validation.arm == arm)].sort_values("replicate").validation_mse.to_numpy()
            benign = select[select.family.isin(("pair_flip", "nuisance_flip", "common_phase90"))].groupby("replicate").alarm_fraction.max().sort_index().to_numpy()
            for axis, name, values in zip(axes, ("relation_flip_AP", "normal_validation_MSE", "max_benign_alarm_fraction"), (ap, normal, benign)):
                require(len(values) == 3, f"Incomplete plotting cells: {condition}/{arm}/{name}")
                x = position + (-.13 if k == 0 else .13)
                axis.errorbar(x, values.mean(), yerr=values.std(ddof=1), color=colors[arm], marker="o", capsize=3,
                              label=arm.replace("_fixed", "") if position == 0 else None)
                axis.scatter(x + np.array([-.035, 0, .035]), values, s=12, color=colors[arm], alpha=.7)
                samples += [{"condition": condition, "arm": arm, "metric": name, "replicate": rep, "value": float(value)}
                            for rep, value in zip(REPLICATES, values)]
    for axis, title in zip(axes, ("Relation flip: all4 JOINT AP", "Normal validation MSE", "Maximum benign alarm fraction")):
        axis.set_title(title, fontsize=10); axis.set_xticks(range(3), CONDITIONS)
        axis.spines[["top", "right"]].set_visible(False); axis.grid(axis="y", alpha=.2)
    axes[0].set_ylim(0, 1.03); axes[0].axhline(.5, ls=":", color="gray", lw=.8)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Frozen terminal checkpoints: 1,280 updates per fit; mean ± sample SD, n=3", fontsize=10)
    figure.savefig(folder / "synthetic_replay.png", dpi=220)
    figure.savefig(folder / "synthetic_replay.pdf", metadata={"CreationDate": None})
    plt.close(figure); table(folder / "figure_input.csv", samples)


def phase_plot(metrics, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    families = [f"phase{angle}_duration{duration}" for duration in PHASE_DURATIONS for angle in PHASE_ANGLES]
    for axis, condition in zip(axes, CONDITIONS):
        for arm, color, offset in zip(ARMS, ("#0072B2", "#D55E00"), (-.1, .1)):
            select = metrics[(metrics.condition == condition) & (metrics.method == arm) & (metrics.form == "joint")]
            means = [select[select.family == family].ap.mean() for family in families]
            deviations = [select[select.family == family].ap.std(ddof=1) for family in families]
            axis.errorbar(np.arange(4) + offset, means, yerr=deviations, marker="o", capsize=3, color=color, label=arm.replace("_fixed", ""))
        axis.set_title(condition); axis.set_xticks(range(4), ["45°\n32", "180°\n32", "45°\n128", "180°\n128"])
        axis.set_ylim(0, 1.03); axis.axhline(.5, color="gray", ls=":", lw=.8)
        axis.set_xlabel("phase / duration (samples)"); axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("all4 JOINT AP"); axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Prespecified phase sensitivity; frozen models and normal q95; mean ± sample SD, n=3", fontsize=10)
    figure.savefig(folder / "phase_sensitivity.png", dpi=220)
    figure.savefig(folder / "phase_sensitivity.pdf", metadata={"CreationDate": None})
    plt.close(figure)


def execute(archive, out, cpu_only=False, include_local_phase=False):
    began = time.monotonic()
    audit = verify_archive(archive); write(out / "archive_audit.json", audit)
    support, neural, runtime = load_historical(neural=not cpu_only)
    environment = {"python": platform.python_version(), "numpy": np.__version__, "cpu_only": cpu_only}
    if not cpu_only:
        environment.update(runtime.setup())
    write(out / "environment.json", environment)
    statistics = read(archive / "fit_statistics.json"); limits = read(archive / "limits.json")
    expected_hashes = read(archive / "data_prediction_sha256.json")
    all_hashes, hash_checks, checks, metrics, validation_rows = {}, [], [], [], []
    for rep in REPLICATES:
        for condition in CONDITIONS:
            cell = f"{rep}-{condition}"
            values, cases, hashes, baseline, baseline_checks, scores = regenerate_cell(
                support, archive, out, rep, condition, expected_hashes, statistics)
            all_hashes.update(hashes); checks.extend(baseline_checks)
            if not cpu_only:
                for arm in ARMS:
                    model, fit_manifest = replay_model(support, neural, archive, rep, condition, arm, statistics[cell])
                    before = neural.state_hash(model)
                    _, forms = predict_forms(neural, model, values["validation"], rep)
                    validation_mse = float(forms["time"].mean())
                    require(np.isclose(validation_mse, fit_manifest["validation_mse"], rtol=SCORE_RTOL, atol=SCORE_ATOL),
                            f"Checkpoint validation replay differs: {cell}/{arm}")
                    validation_rows.append({"replicate": rep, "condition": condition, "arm": arm,
                        "validation_mse": validation_mse, "archived_validation_mse": fit_manifest["validation_mse"], "updates": 1280})
                    for role, x in {"calibration": values["calibration"], **cases}.items():
                        prediction, forms = predict_forms(neural, model, x, rep)
                        key = f"{cell}/{role}/{arm}/prediction"; digest = support.array_sha(prediction)
                        all_hashes[key] = digest
                        hash_checks.append({"key": key, "actual": digest, "expected": expected_hashes[key], "bit_exact": digest == expected_hashes[key]})
                        for form, score in forms.items():
                            scores[f"{role}/{arm}/{form}"] = score
                    require(before == neural.state_hash(model), "Replay changed the trained checkpoint")
                    del model
            with np.load(archive / f"scores-{cell}.npz", allow_pickle=False) as original:
                require(set(scores) <= set(original.files), "Unexpected regenerated score keys")
                if not cpu_only:
                    require(set(scores) == set(original.files), "Not all archived scores were regenerated")
                for key, actual in scores.items():
                    role, method, form = key.split("/")
                    threshold = limits[cell][method][form]
                    check = compare_values(f"{cell}/{key}", actual, original[key], threshold=threshold)
                    if role == "calibration":
                        check["recomputed_q95"] = float(np.quantile(actual, .95, method="linear"))
                        check["archived_q95"] = float(threshold)
                    checks.append(check)
            np.savez_compressed(out / f"scores-{cell}.npz", **scores)
            metrics.extend(metric_rows(support, scores, limits[cell], rep, condition))
            print(f"REPLAYED {cell}", flush=True)
    table(out / "metrics.csv", metrics); table(out / "validation.csv", validation_rows)
    table(out / "numeric_comparisons.csv", checks); write(out / "prediction_hash_comparisons.json", hash_checks)
    write(out / "data_prediction_sha256.json", all_hashes)
    metric_checks = compare_metrics(metrics, archive / "metrics.csv")
    write(out / "metric_comparisons.json", metric_checks)
    table(out / "summary.csv", support.summary(metrics, ["condition", "method", "form", "family"]))
    successful = all(row["within_tolerance"] and row["alarm_mismatches_at_archived_threshold"] == 0 for row in checks)
    successful &= all(row["within_tolerance"] for row in metric_checks)
    write(out / "replay_gate.json", {"passed": successful, "numeric_checks": len(checks),
        "prediction_hashes": len(hash_checks), "exact_prediction_hashes": sum(row["bit_exact"] for row in hash_checks),
        "all_original_score_arrays_recomputed": not cpu_only,
        "policy": "exact source/data identity; predeclared numerical tolerances; unchanged archived-threshold decisions; prediction digest equality reported separately"})
    require(successful, "Replay failed frozen numerical or alarm checks; preserve outputs and investigate")
    if not cpu_only:
        plot_results(pd.DataFrame(metrics), pd.DataFrame(validation_rows), out)
    if include_local_phase:
        require(not cpu_only, "Local phase panel requires neural checkpoint replay")
        phase_panel(support, neural, archive, out, statistics, limits)
    verify_archive(archive)
    manifest = {"status": "COMPLETED", "new_fits": 0, "archived_fits": 18, "archived_updates_per_fit": 1280,
        "source_sha256": {name: sha(HERE / name) for name in ("synthetic_replay.py", "SYNTHETIC_REPLAY.md")},
        "historical_archive_manifest_sha256": sha(archive / "manifest.json"), "cpu_only": cpu_only,
        "local_phase_executed": include_local_phase, "seconds": time.monotonic() - began,
        "output_sha256": {str(path.relative_to(out)): sha(path) for path in sorted(out.rglob("*"))
                          if path.is_file() and path.name != "status.json"}}
    write(out / "manifest.json", manifest)
    return manifest


def self_test():
    support, _, _ = load_historical()
    reference = read(REFERENCE / "data_prediction_sha256.json")
    checked = []
    for role in ("fit", "validation", "calibration", "test"):
        x = normal_data(support, 141111, role, "positive")
        key = f"141111-positive/{'clean' if role == 'test' else role}"
        require(support.array_sha(x) == reference[key], f"Archived generator identity differs: {role}")
        checked.append(f"exact_archived_{role}_array")
    clean = normal_data(support, 141111, "test", "mixed")[:16]
    phase, starts = phase_perturbation(clean, support.A2, 180, 128, PHASE_SEED_OFFSET + 141111 + 128)
    flip = support.A2.alter(clean.astype(float), "relation_flip").astype(np.float32)
    error = float(np.max(np.abs(phase - flip)))
    require(error <= 1e-5 and np.all(starts == 0), "Global phase180 sign-flip equivalence failed")
    first, starts = phase_perturbation(clean, support.A2, 45, 32, PHASE_SEED_OFFSET + 141111 + 32)
    second, other_starts = phase_perturbation(clean, support.A2, 180, 32, PHASE_SEED_OFFSET + 141111 + 32)
    require(np.array_equal(starts, other_starts), "Phase angles did not share placement RNG")
    require(np.array_equal(first[:, :, [0,2,3]], clean[:, :, [0,2,3]]), "Unselected channels changed")
    for i, start in enumerate(starts):
        keep = np.ones(128, dtype=bool); keep[start:start+32] = False
        require(np.array_equal(first[i, keep], clean[i, keep]), "Local phase modified samples outside its interval")
    checked += ["phase180_full_window_matches_flip", "phase_angles_share_placement_rng", "local_phase_only_modifies_selected_channel_interval"]
    return {"status": "PASSED", "checks": checked, "phase180_flip_max_difference": error, "checkpoints_evaluated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--include-local-phase", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return
    require(args.archive is not None and args.out is not None, "Provide --archive and --out")
    require(not args.out.exists(), "Output exists; preserve it and use a fresh directory")
    args.out.mkdir(parents=True)
    write(args.out / "status.json", {"status": "RUNNING"})
    try:
        if args.audit_only:
            write(args.out / "archive_audit.json", verify_archive(args.archive))
        else:
            execute(args.archive.resolve(), args.out.resolve(), args.cpu_only, args.include_local_phase)
        write(args.out / "status.json", {"status": "COMPLETED"})
    except Exception as exc:
        write(args.out / "status.json", {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
