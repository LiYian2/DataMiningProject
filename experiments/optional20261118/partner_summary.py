"""Descriptive tables/plots from complete partner outputs; never selects a model."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from .partner_data import SPEC, CONDITIONS, ARMS, PRIMARY, positive_order
from .partner_common import read, require, write, sha


def grouped(frame, keys, columns):
    rows = []
    for key, part in frame.groupby(keys, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key)); row["replicates"] = len(part)
        require(len(part) == 5 and len(set(part.replicate)) == 5, "Summary requires five distinct independent replicates")
        for column in columns:
            values = pd.to_numeric(part[column], errors="raise").dropna().to_numpy(float)
            require(len(values) in (0, 5), "Partially missing five-replicate result")
            row.update({column+"_n": len(values), column+"_mean": float(values.mean()) if len(values) else None,
                        column+"_sample_sd": float(values.std(ddof=1)) if len(values) else None})
        rows.append(row)
    return pd.DataFrame(rows)


def contrasts(metrics):
    neural = metrics[metrics.method == "CATCH"]
    keys = ["replicate", "data_seed", "model_seed", "condition", "choice", "family", "score_form", "prevalence_requested"]
    require(not neural.duplicated(keys+["arm"]).any(), "Duplicate paired neural result")
    wide = neural.pivot(index=keys, columns="arm", values="ap")
    require(set(wide.columns) == set(ARMS) and not wide.isna().any().any(), "Incomplete paired AP")
    rows = wide.reset_index(); rows["contrast"] = "frequency_minus_shared"; rows["reference_condition"] = "within_condition"
    rows["difference"] = rows.frequency - rows.shared
    result = [rows]
    pairing = [x for x in keys if x != "condition"]
    different = rows[rows.condition == "different"].set_index(pairing)
    for reference in ("same", "none"):
        other = rows[rows.condition == reference].set_index(pairing)
        require(different.index.equals(other.index), "Unpaired condition interaction")
        interaction = different.reset_index()
        interaction["reference_condition"] = reference
        interaction["contrast"] = "mask_increment_different_minus_reference"
        interaction["difference"] = different.difference.to_numpy() - other.difference.to_numpy()
        interaction["frequency"] = np.nan; interaction["shared"] = np.nan
        result.append(interaction)
    return pd.concat(result, ignore_index=True)


def validate_tables(metrics, benign):
    require(len(metrics) == 2250 and len(benign) == 675, "Full evaluation table count differs")
    keys = ["replicate", "condition", "arm", "choice", "method", "family", "score_form", "prevalence_requested"]
    require(not metrics.duplicated(keys).any(), "Duplicate result identity")
    for (replicate, condition), part in metrics.groupby(["replicate", "condition"]):
        require(replicate in range(1, 6) and condition in CONDITIONS, "Unexpected replicate/condition")
        neural = part[part.method == "CATCH"]
        require(len(neural) == 120 and set(neural.arm) == set(ARMS) and set(neural.choice) == {"best", "terminal"}
                and set(neural.score_form) == {"TIME", "FREQ", "JOINT"}, "Missing neural factorial identity")
        for (_, _, _, prevalence), rows in neural.groupby(["arm", "choice", "score_form", "prevalence_requested"]):
            require(len(rows) == 5 and set(rows.family) == set(SPEC["families"])-set(SPEC["benign_families"]), "Missing perturbation family")
            require((rows.positive_records == int(2048*prevalence)).all() and (rows.records == 2048).all(), "Changed prevalence/record unit")
        baselines = part[part.method != "CATCH"]
        require(len(baselines) == 30 and set(baselines.method) == set(SPEC["baseline_names"])
                and set(baselines.arm) == {"frequency"} and set(baselines.choice) == {"normal_fit"}, "Baseline grid differs")
    unavailable = (metrics.method == "known_relation") & (metrics.condition == "none")
    require((~metrics.available == unavailable).all() and metrics.loc[~unavailable, "ap"].notna().all()
            and metrics.loc[unavailable, "ap"].isna().all(), "Null/availability contract differs")
    require(metrics.loc[~unavailable, "ap"].between(0, 1).all(), "Invalid AP")
    require(not benign.duplicated([x for x in keys if x != "prevalence_requested"]).any(), "Duplicate benign result")


def audit_saved_scores(metrics, benign, values, cell):
    """Independent sklearn AP/count replay from saved score vectors, no inference."""
    from sklearn.metrics import average_precision_score
    indices = np.asarray(values["positive_indices"])
    require(np.array_equal(indices, positive_order(cell)[:1024]), "Saved positive subset changed")
    expected_keys = {"positive_indices"}
    for _, row in metrics.iterrows():
        if not row.available:
            continue
        prefix = f"{row.choice}_{row.method}_{row.score_form}"
        clean = values[prefix+"_clean"]; changed = values[prefix+"_"+row.family]
        expected_keys.update((prefix+"_clean", prefix+"_"+row.family))
        require(clean.shape == (2048,) and changed.shape == (1024,)
                and np.isfinite(clean).all() and np.isfinite(changed).all(), "Saved score support differs")
        count = int(row.prevalence_requested*2048)
        labels = np.zeros(2048, bool); labels[indices[:count]] = True
        scores = clean.copy(); scores[indices[:count]] = changed[:count]; alarm = scores > row.threshold
        actual = dict(ap=float(average_precision_score(labels, scores)), detected=int(alarm[labels].sum()),
                      recall=float(alarm[labels].mean()), false_positive_records=int(alarm[~labels].sum()),
                      fpr=float(alarm[~labels].mean()), clean_fpr=float((clean > row.threshold).mean()))
        require(all(np.isclose(actual[key], row[key], rtol=1e-12, atol=1e-12) for key in actual),
                "Metrics fail independent raw-score AP/count replay")
    for _, row in benign.iterrows():
        if not row.available:
            continue
        prefix = f"{row.choice}_{row.method}_{row.score_form}"
        clean = values[prefix+"_clean"]; changed = values[prefix+"_"+row.family]
        expected_keys.update((prefix+"_clean", prefix+"_"+row.family))
        require(changed.shape == (2048,) and np.isfinite(changed).all(), "Benign score support differs")
        actual = dict(clean_fpr=float((clean > row.threshold).mean()), benign_fpr=float((changed > row.threshold).mean()),
                      newly_alarming_fraction=float(((changed > row.threshold) & ~(clean > row.threshold)).mean()))
        require(all(np.isclose(actual[key], row[key], rtol=1e-12, atol=1e-12) for key in actual),
                "Benign metrics fail raw-score replay")
    require(set(values) == expected_keys, "Missing or undeclared raw score vector")


def audit_calibration(folder, calibration):
    with np.load(folder / "normal_scores.npz", allow_pickle=False) as saved:
        expected = set()
        for choice, candidate in calibration["candidates"].items():
            for form, threshold in candidate["thresholds"].items():
                key = f"{choice}_{form}"; expected.add(key); values = saved[key]
                require(values.shape == (2048,) and np.isfinite(values).all()
                        and float(np.quantile(values, .95, method="linear")) == threshold,
                        "Normal threshold does not reproduce from saved calibration scores")
        for method, row in calibration["baselines"].items():
            if row["available"]:
                key = f"baseline_{method}"; expected.add(key); values = saved[key]
                require(values.shape == (2048,) and np.isfinite(values).all()
                        and float(np.quantile(values, .95, method="linear")) == row["threshold"],
                        "Baseline normal threshold does not reproduce")
        require(set(saved.files) == expected, "Calibration score set differs")


def figures(folder, metrics, paired, training, mask_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"frequency": "#0072B2", "shared": "#D55E00"}
    primary = metrics[(metrics.method == "CATCH") & (metrics.choice == "best") & (metrics.score_form == "TIME")
                      & (metrics.prevalence_requested == .05) & metrics.family.isin(PRIMARY)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True)
    for column, family in enumerate(PRIMARY):
        ax = axes[0, column]; bx = axes[1, column]
        for j, condition in enumerate(CONDITIONS):
            for arm, shift in (("frequency", -.12), ("shared", .12)):
                values = primary[(primary.condition == condition) & (primary.arm == arm) & (primary.family == family)].sort_values("replicate").ap.to_numpy()
                ax.scatter(j+shift+np.linspace(-.035, .035, 5), values, s=18, color=colors[arm], alpha=.65,
                           label=arm if j == 0 else None)
                ax.errorbar(j+shift, values.mean(), yerr=values.std(ddof=1), marker="_", ms=13, capsize=3, color=colors[arm])
            delta = paired[(paired.contrast == "frequency_minus_shared") & (paired.condition == condition)
                           & (paired.family == family) & (paired.choice == "best") & (paired.score_form == "TIME")
                           & (paired.prevalence_requested == .05)].difference.to_numpy()
            bx.scatter(j+np.linspace(-.06, .06, 5), delta, s=18, color="#009E73", alpha=.65)
            bx.errorbar(j, delta.mean(), yerr=delta.std(ddof=1), marker="_", ms=13, capsize=3, color="#006349")
        ax.axhline(102/2048, color=".5", linestyle=":", lw=1); ax.set_ylim(0, 1.03)
        ax.set_title(family.replace("_", " ")); ax.set_ylabel("Whole-record AP")
        bx.axhline(0, color=".5", lw=1); bx.set_ylabel("Paired AP: frequency − shared")
        bx.set_xticks(range(3), CONDITIONS); bx.set_xlim(-.45, 2.45)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Partner task: best normal-MSE checkpoint, TIME, 4.98% altered records")
    fig.text(.5, .012, "Dots: five paired data/model replicates. Bars: mean ± sample SD, descriptive only. No significance claim.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .95))
    for suffix in ("png", "pdf"): fig.savefig(folder / f"partner_results.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(9, 8.5), sharex=True)
    for i, condition in enumerate(CONDITIONS):
        for j, arm in enumerate(ARMS):
            ax = axes[i, j]
            for rep, part in training[(training.condition == condition) & (training.arm == arm)].groupby("replicate"):
                ax.plot(part["update"], part.validation_mse, alpha=.8, lw=1, label=f"r{rep}")
                chosen = part.loc[part.validation_mse.idxmin()]
                ax.scatter([chosen["update"]], [chosen.validation_mse], marker="*", s=50, zorder=3)
            ax.set_title(f"{condition} / {arm}"); ax.set_ylabel("Normal all-channel TIME MSE")
            ax.set_xlabel("Optimizer updates"); ax.set_ylim(bottom=0)
    axes[0, 0].legend(ncol=5, fontsize=7, frameon=False)
    fig.suptitle("Fixed 1,280-update trajectories; stars select normal validation minima")
    fig.tight_layout(rect=(0, 0, 1, .96))
    for suffix in ("png", "pdf"): fig.savefig(folder / f"partner_learning_curves.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(9, 7.2), sharex=True, sharey=True)
    for i, condition in enumerate(CONDITIONS):
        for j, arm in enumerate(ARMS):
            part = mask_rows[(mask_rows.condition == condition) & (mask_rows.arm == arm) & (mask_rows.choice == "best")]
            matrix = part.groupby(["patch", "key_channel"]).expected_keep.mean().unstack().T.to_numpy()
            im = axes[i, j].imshow(matrix, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
            axes[i, j].set_title(f"{condition} / {arm}"); axes[i, j].set_yticks(range(4))
            axes[i, j].set_ylabel("Key channel (query = 0)"); axes[i, j].set_xlabel("Full-FFT overlapping patch index")
    fig.suptitle("Normal-validation expected keep probability; average of five best checkpoints")
    fig.subplots_adjust(left=.1, right=.88, bottom=.08, top=.89, hspace=.6, wspace=.2)
    bar = fig.add_axes([.91, .14, .02, .66]); fig.colorbar(im, cax=bar)
    for suffix in ("png", "pdf"): fig.savefig(folder / f"partner_normal_masks.{suffix}", dpi=180)
    plt.close(fig)


def build_summary(frozen, folder):
    folder = Path(folder); package = Path(frozen["package"])
    metrics = []; benign = []; training = []; normal = []; mask_rows = []; fit_rows = []
    for cell in frozen["cells"]:
        metrics.append(pd.read_csv(package / "evaluation" / cell["id"] / "metrics.csv"))
        benign.append(pd.read_csv(package / "evaluation" / cell["id"] / "benign.csv"))
        with np.load(package / "evaluation" / cell["id"] / "raw_scores.npz", allow_pickle=False) as raw:
            audit_saved_scores(metrics[-1], benign[-1], {key: raw[key] for key in raw.files}, cell)
        fit = read(package / "fits" / cell["id"] / "fit.json")
        fit_rows.append(dict(**cell, best_update=fit["best_update"], best_validation_mse=fit["best_validation_mse"],
            terminal_validation_mse=fit["terminal_validation_mse"], updates=fit["updates"], seconds=fit["seconds"],
            validation_seconds=fit["validation_seconds"], parameters=fit["parameters"], initial_state_sha256=fit["initial_state_sha256"],
            order_prefix_sha256=fit["order_prefix_sha256"], **{f"{key}_checkpoint_sha256": value for key, value in fit["checkpoint_sha256"].items()}))
        for row in read(package / "fits" / cell["id"] / "history.json"):
            training.append(dict(**cell, **{key: value for key, value in row.items() if key != "validation_by_channel"}))
        calibration = read(package / "calibration" / cell["id"] / "calibration.json")
        audit_calibration(package / "calibration" / cell["id"], calibration)
        profiles = read(package / "calibration" / cell["id"] / "normal_mask_profiles.json")
        for choice, candidate in calibration["candidates"].items():
            normal.append(dict(**cell, choice=choice, **candidate["diagnostics"],
                               **{key+"_threshold": value for key, value in candidate["thresholds"].items()},
                               expected_offdiagonal_keep=profiles[choice]["offdiagonal_expected_density"],
                               sampled_across_patch_std=profiles[choice]["sampled_across_patch_std"]))
            profile = profiles[choice]["expected_keep_by_patch"]
            for patch, matrix in enumerate(profile):
                for key in range(4):
                    mask_rows.append(dict(**cell, choice=choice, patch=patch, key_channel=key, expected_keep=matrix[0][key]))
    metrics, benign = pd.concat(metrics, ignore_index=True), pd.concat(benign, ignore_index=True)
    validate_tables(metrics, benign)
    training, normal, mask_rows = pd.DataFrame(training), pd.DataFrame(normal), pd.DataFrame(mask_rows)
    require(len(training) == 600 and len(normal) == 60 and len(mask_rows) == 7440, "Normal audit table incomplete")
    paired = contrasts(metrics)
    keys = ["condition", "arm", "choice", "method", "family", "score_form", "prevalence_requested"]
    summary = grouped(metrics, keys, ["ap", "recall", "fpr", "clean_fpr"])
    benign_summary = grouped(benign, keys[:-1], ["clean_fpr", "benign_fpr", "newly_alarming_fraction"])
    contrast_summary = grouped(paired, ["contrast", "condition", "reference_condition", "choice", "family", "score_form", "prevalence_requested"], ["difference"])
    tables = dict(metrics=metrics, metric_summary=summary, benign=benign, benign_summary=benign_summary,
                  paired_contrasts=paired, contrast_summary=contrast_summary, training=training,
                  normal_calibration=normal, normal_mask_profiles=mask_rows, fits=pd.DataFrame(fit_rows))
    for name, table in tables.items(): table.to_csv(folder / f"{name}.csv", index=False)
    figures(folder, metrics, paired, training, mask_rows)
    selected = summary[(summary.method == "CATCH") & (summary.choice == "best") & (summary.score_form == "TIME")
                       & (summary.prevalence_requested == .05) & summary.family.isin(PRIMARY)]
    lines = ["# Optional cross-frequency partner experiment", "", "Independent appendix; the frozen main report and its 45-identity campaign are unchanged.", "",
        "30 new target-visible small CATCH fits: same/different/no reliable partner × frequency/shared × five paired data/model replicates. "
        "Each trained for exactly 1,280 updates. Best normal-validation checkpoint is primary; terminal, FREQ/JOINT, benign controls and all null/negative results remain in the CSVs.", "",
        "| Condition | Arm | Perturbation | TIME AP, mean ± sample SD |", "|---|---|---|---:|"]
    for _, row in selected.iterrows():
        lines.append(f"| {row.condition} | {row.arm} | {row.family} | {row.ap_mean:.6f} ± {row.ap_sample_sd:.6f} |")
    lines += ["", "Primary prevalence is 102/2,048 = 4.98046875%; 50% is a separate sensitivity. "
        "Every observation is an independent complete periodic 128-point record, not an industrial timestamp or event. "
        "In the no-partner condition, phase transformations preserve the normal joint law; the transformation labels do not turn them into physically detectable anomalies.", "",
        "The dense per-band ridge can retain both partners, and shared CATCH retains frequency-dependent attention and unrestricted neighbor union. "
        "The privileged relation score is unavailable, recorded as NA, when no true partner exists. The power control retains its full outcomes. "
        "No result is removed for failing a performance threshold.", "",
        "All seeds, initial tensors, training orders, normal data, checkpoint choices, calibration thresholds and test records are pinned by the staged receipts. "
        "TIME, FREQ and JOINT use separate normal q95 thresholds. FREQ uses complex-modulus local FFT error with patch32/stride1 geometric coverage; "
        "JOINT recomputes float64 TIME + 0.05 × FREQ. Mean squared prediction error includes Monte Carlo prediction variance.", "",
        "Five descriptive paired replicates are not a significance test, a causal graph recovery claim, or evidence of universal mask superiority. "
        "Normal scaling and window RevIN remain active; the fixed update cap is not proof of convergence. "
        "Whole-record phase preservation does not establish the behavior of local boundaries, longer attacks or live deployment. "
        "This new task uses learned graphs and does not inherit outcomes from the old CPU selector, oracle-graph or target-visibility studies.", "",
        "Raw values: `metrics.csv`, `benign.csv`, `paired_contrasts.csv`. Descriptive summaries: `metric_summary.csv`, "
        "`benign_summary.csv`, `contrast_summary.csv`. Normal audits: `training.csv`, `fits.csv`, `normal_calibration.csv`, `normal_mask_profiles.csv`.", "",
        "Figures: `partner_results.png`, `partner_learning_curves.png`, `partner_normal_masks.png` (PDF copies available). "
        "The raw model scores and construction metadata remain under each `evaluation/<fit_id>/`; neural checkpoints remain under `fits/<fit_id>/`."]
    (folder / "PARTNER_RESULTS.md").write_text("\n".join(lines)+"\n")
    evidence = dict(status="PASSED", formal_neural_fits=30, independent_replicates=5, metric_rows=len(metrics),
        benign_rows=len(benign), paired_contrast_rows=len(paired), normal_history_rows=len(training), normal_checkpoint_rows=len(normal),
        raw_table_sha256={name+".csv": sha(folder / f"{name}.csv") for name in tables}, no_significance_test=True,
        preserves_unavailable_known_relation=True, model_selection_from_normal_only=True,
        independent_sklearn_ap_and_raw_count_replay=True, normal_threshold_replay=True)
    write(folder / "summary_acceptance.json", evidence)
    return evidence
