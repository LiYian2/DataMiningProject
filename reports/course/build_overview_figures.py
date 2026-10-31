"""Redraw overview figures from small archived tables, without model execution.

Run from any directory:
    python reports/course/build_overview_figures.py
The source CSVs are byte-identical archived evidence. Derived tables and a hash
manifest make every plotted numerical quantity inspectable without raw data.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = HERE / "evidence"
FIGURES = HERE / "figures"
SWAT = ROOT / "experiments/swat/evidence"
BLUE, ORANGE, TEAL, INK = "#2563a6", "#d27123", "#278577", "#243447"
SEED_COLORS = {2021: BLUE, 2022: ORANGE, 2023: TEAL}
PRODUCTS = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig, stem):
    for suffix in ("png", "pdf"):
        path = FIGURES / f"{stem}.{suffix}"
        fig.savefig(path, dpi=200, facecolor="white", metadata={"Creator": "CATCH project"})
        PRODUCTS.append(path)
    plt.close(fig)


def save_table(frame, name):
    path = EVIDENCE / name
    frame.to_csv(path, index=False, float_format="%.12g")
    PRODUCTS.append(path)


def clean_axis(ax, horizontal=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if horizontal else "y", alpha=.17, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, colors=INK)


def card(ax, x, y, w, h, title, body, face="#eef4fa", edge="#bfd0e0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                              linewidth=1.1, edgecolor=edge, facecolor=face))
    ax.text(x + .018, y + h - .045, title, weight="bold", size=11.5, va="top", color=INK)
    ax.text(x + .018, y + h - .115, body, size=10.4, va="top", color=INK, linespacing=1.55)


def workflow():
    fig, ax = plt.subplots(figsize=(13.5, 7.1))
    fig.subplots_adjust(left=.025, right=.975, bottom=.035, top=.94)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.01, .99, "Can additional industrial observations become useful anomaly evidence?",
            size=17, weight="bold", va="top", color=INK)
    card(ax, .015, .665, .39, .225, "SWaT: reproduction and diagnosis",
         "Released score and label protocols, separately\nCommon normal-q99 comparison with PCA / IF\nNumerical failures, window effects, sustained coverage")
    card(ax, .44, .665, .545, .225, "HAI + HAIEnd: paired views of the same process",
         "Fixed 15 scored targets (T15); base29 = targets + 14 controls\nCATCH input: 50 slots = base29 + 21 available slots\nNormal fit / validation / calibration are split before windowing",
         face="#edf5f2", edge="#bbd6cd")
    ax.text(.017, .615, "HAI research questions and controls", size=13, weight="bold", color=INK)
    w = .207
    xs = [.015, .263, .511, .759]
    bodies = [
        "Audit meanings and timestamps\nQuantify redundant observations\nTest fixed real / copy controls\nKeep target and input roles fixed",
        "Frequency-specific vs shared\nStrict-independent mask control\nDocumented-loop prior and\nshuffled / density-matched controls",
        "AP + normal false alarms\nEvent hit + internal coverage\nRankings with missed events\nPartial target labels, not roots",
        "Normal drift: frozen pipeline\nWeak / sustained perturbations\nScore availability at report time\nBounded failure cases retained",
    ]
    titles = ["1  Information", "2  Relationships", "3  Alarms + inspection", "4  Operating limits"]
    for x, title, body in zip(xs, titles, bodies):
        card(ax, x, .23, w, .33, title, body, face="#f6f8fb", edge="#cbd5df")
    for x, next_x in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((x + w + .008, .395), (next_x - .012, .395),
                                    arrowstyle="-|>", mutation_scale=13, color="#8192a5", linewidth=1.5))
    ax.text(.018, .145, "The arrows organize evidence. These are separate controlled experiments, not one combined new model.",
            size=11.2, weight="bold", color=INK)
    ax.text(.018, .075, "SWaT published-protocol results stay separate from controlled HAI results. HAIEnd is not an independent dataset.\n"
            "Normal prediction, detection, localization and timely availability answer different questions; no universal superiority is assumed.",
            size=10.5, color="#506276", linespacing=1.6)
    save_figure(fig, "overview-workflow")


def swat():
    published = pd.read_csv(SWAT / "published_protocol.csv")
    common = pd.read_csv(SWAT / "per_seed.csv")
    protocol = json.loads((ROOT / "experiments/swat/protocol.json").read_text())
    refs = protocol["paper"]
    assert len(published) == 6 and len(common) == 10
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    fig.subplots_adjust(left=.12, right=.97, bottom=.19, top=.88, hspace=.58, wspace=.29)
    fig.suptitle("SWaT: faithful protocol reporting and practical alarm comparisons", x=.08,
                 ha="left", y=.98, size=17, weight="bold", color=INK)
    fig.text(.08, .925, "Published score/label protocols above; shared normal-q99 evaluation below. Three seeds are shown individually.", size=11, color="#506276")
    for ax, model, metric, reference, title, ylabel in [
        (axes[0, 0], "catch-score", "roc_auc", refs["catch_score_roc_auc"], "A  Published CATCH-score", "ROC-AUC (0–1)"),
        (axes[0, 1], "catch-label", "affiliation_f1", refs["catch_label_affiliation_f1"], "B  Published CATCH-label", "Affiliation F1 (0–1)"),
    ]:
        part = published[published.model.eq(model)].sort_values("seed")
        assert part.seed.tolist() == [2021, 2022, 2023]
        ax.axhline(reference, color="#707b88", ls="--", lw=1.3, label=f"Paper v5 reference: {reference:.3f}")
        for i, row in enumerate(part.itertuples(index=False)):
            y = getattr(row, metric)
            ax.scatter(i, y, s=65, color=SEED_COLORS[row.seed], zorder=3)
            ax.annotate(f"{y:.4f}", (i, y), xytext=(0, 8), textcoords="offset points", ha="center", size=9.6)
        lo, hi = min(part[metric].min(), reference), max(part[metric].max(), reference)
        pad = max((hi-lo)*.48, .0012)
        ax.set(xlim=(-.5, 2.5), ylim=(lo-pad*.45, hi+pad), xticks=[0, 1, 2],
               xticklabels=["2021", "2022", "2023"], xlabel="Training seed", ylabel=ylabel)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
        clean_axis(ax)
    models = ["catch-score", "catch-label", "iforest", "pca"]
    labels = ["CATCH-score", "CATCH-label", "Isolation Forest", "PCA (one fit)"]
    for ax, metric, xlabel, title, xlim in [
        (axes[1, 0], "average_precision", "Average precision (percentage points)", "C  Common evaluation: point ranking", (0, 80)),
        (axes[1, 1], "normal_point_fpr", "Normal-point false-positive rate (%)", "D  Common evaluation: normal false alarms", (0, 80)),
    ]:
        for i, model in enumerate(models):
            part = common[common.model.eq(model)].sort_values("seed")
            for row in part.itertuples(index=False):
                offset = 0 if len(part) == 1 else (row.seed-2022)*.13
                ax.scatter(100*getattr(row, metric), i+offset, color=SEED_COLORS[row.seed], s=45,
                           zorder=3, marker="D" if model == "pca" else "o")
        ax.set(xlim=xlim, yticks=range(len(models)), yticklabels=labels, xlabel=xlabel,
               ylim=(3.55, -.55))
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        clean_axis(ax, horizontal=True)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=str(s)) for s, c in SEED_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .047), ncol=3,
               frameon=False, title="Seed (same colors in all panels)", fontsize=9, title_fontsize=9)
    fig.text(.08, .025, "Score and label are separate training/protocol configurations. PCA uses one deterministic full-SVD fit. No point adjustment or uncertainty bars.",
             size=9.1, color="#506276")
    save_figure(fig, "overview-swat")
    rows = []
    for model, metric in [("catch-score", "roc_auc"), ("catch-label", "affiliation_f1")]:
        v = published.loc[published.model.eq(model), metric]
        rows.append({"protocol": "published", "model": model, "metric": metric,
                     "count": len(v), "mean": v.mean(), "sample_sd": v.std(ddof=1)})
    save_table(pd.DataFrame(rows), "overview-swat-published-summary.csv")


def information_and_masks():
    redundancy = pd.read_csv(EVIDENCE / "overview-context-redundancy.csv")
    current = redundancy[redundancy.model.eq("current")]
    channels = current.groupby("channel").agg(periods=("r2", "size"), minimum_r2=("r2", "min"), maximum_r2=("r2", "max")).reset_index()
    assert len(channels) == 21 and channels.periods.eq(5).all()
    assert len(current[["record", "role"]].drop_duplicates()) == 5
    channels["above_099_all_five"] = channels.minimum_r2.gt(.99)
    counts = [int(channels.above_099_all_five.sum()), int((~channels.above_099_all_five).sum())]
    save_table(channels, "overview-context-five-period-summary.csv")

    metrics = pd.read_csv(EVIDENCE / "overview-m6-metrics.csv")
    assets = pd.read_csv(EVIDENCE / "overview-m6-training-assets.csv")
    assert metrics.seed.eq(2021).all() and assets.updates.eq(1152).all()
    names = ["frequency", "shared", "independent"]
    rows = []
    for mask in names:
        for record in (1, 2):
            def arm(context):
                z = metrics[metrics["mask"].eq(mask) & metrics.context.eq(context)
                            & metrics.scoring.eq("time") & metrics.record.eq(record)]
                assert len(z) == 1
                return z.iloc[0]
            real, zero = arm("real"), arm("zero")
            assert real.points == zero.points and real.events == zero.events
            rows.append({"mask": mask, "record": record, "seed": 2021,
                         "events": int(real.events), "points": int(real.points),
                         "real_ap": real.ap, "zero_ap": zero.ap,
                         "delta_ap_pp": 100*(real.ap-zero.ap),
                         "real_event_macro_coverage": real.event_macro_coverage,
                         "zero_event_macro_coverage": zero.event_macro_coverage,
                         "delta_event_macro_coverage_pp": 100*(real.event_macro_coverage-zero.event_macro_coverage),
                         "delta_normal_fpr_pp": 100*(real.normal_fpr-zero.normal_fpr)})
    effects = pd.DataFrame(rows)
    save_table(effects, "overview-m6-time-effects.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.0, 1.4, 1.4]})
    fig.subplots_adjust(left=.07, right=.985, top=.73, bottom=.32, wspace=.58)
    fig.suptitle("Information and relationship controls: separate steps of the argument", x=.045,
                 ha="left", y=.965, fontsize=17, weight="bold", color=INK)
    fig.text(.045, .885, "A: early 21-field redundancy audit. B–C: a later, separately chosen fixed real3 extension; one matched training seed.",
             size=11, color="#506276")
    ax = axes[0]
    bars = ax.bar([0, 1], counts, width=.63, color=[TEAL, "#aab5c3"], zorder=3)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x()+bar.get_width()/2, n+.4, str(n), ha="center", weight="bold", fontsize=16, color=INK)
    ax.set(xticks=[0, 1], xticklabels=["R² > 0.99\nin all five", "At least one\nR² ≤ 0.99"],
           ylim=(0, 22), yticks=[0, 5, 10, 15, 20], ylabel="Number of End fields")
    ax.set_title("A  Predictability from base29", loc="left", fontsize=11.5, weight="bold", pad=15)
    clean_axis(ax)
    for ax, field, title in [
        (axes[1], "delta_ap_pp", "B  M6: real3 − zero, AP"),
        (axes[2], "delta_event_macro_coverage_pp", "C  M6: real3 − zero, coverage"),
    ]:
        ax.axvline(0, color="#6b7785", lw=1, zorder=2)
        for record, offset, color in [(1, -.17, BLUE), (2, .17, ORANGE)]:
            values = effects[effects.record.eq(record)].set_index("mask").loc[names, field].to_numpy()
            positions = np.arange(3)+offset
            ax.barh(positions, values, height=.29, color=color, zorder=3, label=f"test{record}")
            for y, v in zip(positions, values):
                ax.annotate(f"{v:+.3f}", (v, y), xytext=(4 if v>=0 else -4, 0),
                            textcoords="offset points", ha="left" if v>=0 else "right", va="center", fontsize=9.4)
        low, high = min(0, effects[field].min()), max(0, effects[field].max())
        pad = max(high-low, .1)*.30
        ax.set(yticks=range(3), yticklabels=["Frequency-specific", "Shared", "Strict-independent"],
               ylim=(2.55, -.55), xlim=(low-pad, high+pad), xlabel="Change (percentage points)")
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=15)
        clean_axis(ax, horizontal=True)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.65, .198), ncol=2, frameon=False, fontsize=10)
    fig.text(.045, .14, "A: normal Ridge prediction, 29 current inputs; validation1/2, calibration1/2 and train3. High R² does not prove zero incremental value.",
             fontsize=9.3, color="#506276")
    fig.text(.045, .095, "B–C: all arms retain base29 and 21 extra slots; real3 fills three slots, zero fills none. This is not target-only vs context. Seed 2021, 1,152 updates.",
             fontsize=9.3, color="#506276")
    fig.text(.045, .05, "real3 = DM-PWIT-03 / DM-HT01-D / DM-TWIT-04 (not the three low-R² fields in A). Coverage averages all 14 / 38 events, including misses.",
             fontsize=9.3, color="#506276")
    save_figure(fig, "overview-hai-information-relations")


def swat_report():
    """Print-size 6.4-inch counterpart; the report caption carries scope notes."""
    published = pd.read_csv(SWAT / "published_protocol.csv")
    common = pd.read_csv(SWAT / "per_seed.csv")
    refs = json.loads((ROOT / "experiments/swat/protocol.json").read_text())["paper"]
    with plt.rc_context({"font.size": 8.2, "axes.labelsize": 8.2,
                         "xtick.labelsize": 8, "ytick.labelsize": 8}):
        fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.9))
        fig.subplots_adjust(left=.16, right=.975, bottom=.14, top=.945, hspace=.72, wspace=.60)
        for ax, model, metric, reference, title, ylabel in [
            (axes[0, 0], "catch-score", "roc_auc", refs["catch_score_roc_auc"], "A  Published score", "ROC-AUC"),
            (axes[0, 1], "catch-label", "affiliation_f1", refs["catch_label_affiliation_f1"], "B  Published label", "Affiliation F1"),
        ]:
            part = published[published.model.eq(model)].sort_values("seed")
            ax.axhline(reference, color="#707b88", ls="--", lw=1,
                       label=f"Paper: {reference:.3f}")
            for i, row in enumerate(part.itertuples(index=False)):
                y = getattr(row, metric)
                ax.scatter(i, y, s=26, color=SEED_COLORS[row.seed], zorder=3)
                ax.annotate(f"{y:.4f}", (i, y), xytext=(0, 6), textcoords="offset points",
                            ha="center", size=8)
            lo, hi = min(part[metric].min(), reference), max(part[metric].max(), reference)
            pad = max((hi-lo)*.55, .0012)
            ax.set(xlim=(-.5, 2.5), ylim=(lo-pad*.55, hi+pad), xticks=[0, 1, 2],
                   xticklabels=["2021", "2022", "2023"], xlabel="Training seed", ylabel=ylabel)
            ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=8)
            ax.legend(loc="lower left", frameon=False, fontsize=8, handlelength=1.5,
                      borderaxespad=.2)
            clean_axis(ax)
        models = ["catch-score", "catch-label", "iforest", "pca"]
        for ax, metric, title, xlabel in [
            (axes[1, 0], "average_precision", "C  Common-q99 AP", "AP (%)"),
            (axes[1, 1], "normal_point_fpr", "D  Common-q99 FPR", "Normal-point FPR (%)"),
        ]:
            for i, model in enumerate(models):
                part = common[common.model.eq(model)].sort_values("seed")
                for row in part.itertuples(index=False):
                    offset = 0 if len(part)==1 else (row.seed-2022)*.15
                    ax.scatter(100*getattr(row, metric), i+offset, color=SEED_COLORS[row.seed],
                               s=23, zorder=3, marker="D" if model=="pca" else "o")
            ax.set(xlim=(0, 80), xticks=[0, 20, 40, 60, 80], ylim=(3.55, -.55),
                   yticks=range(4), yticklabels=["CATCH-score", "CATCH-label", "IF", "PCA"], xlabel=xlabel)
            ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=8)
            clean_axis(ax, horizontal=True)
        handles = [plt.Line2D([], [], color=c, marker="o", markersize=4, ls="", label=str(s))
                   for s, c in SEED_COLORS.items()]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.56, .018), ncol=3,
                   frameon=False, fontsize=8, handletextpad=.4, columnspacing=1.4)
        save_figure(fig, "overview-swat-report")


def hai_report():
    """Three vertically arranged panels at print size, with 8–9-point labels."""
    channels = pd.read_csv(EVIDENCE / "overview-context-five-period-summary.csv")
    effects = pd.read_csv(EVIDENCE / "overview-m6-time-effects.csv")
    counts = [int(channels.above_099_all_five.sum()), int((~channels.above_099_all_five).sum())]
    names = ["frequency", "shared", "independent"]
    with plt.rc_context({"font.size": 8.4, "axes.labelsize": 8.4,
                         "xtick.labelsize": 8.2, "ytick.labelsize": 8.2}):
        fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.8),
                                 gridspec_kw={"height_ratios": [.72, 1, 1]})
        fig.subplots_adjust(left=.25, right=.96, bottom=.15, top=.95, hspace=.83)
        ax = axes[0]
        bars = ax.barh([0, 1], counts, height=.54, color=[TEAL, "#aab5c3"], zorder=3)
        for bar, n in zip(bars, counts):
            ax.text(n+.35, bar.get_y()+bar.get_height()/2, str(n), va="center", weight="bold", fontsize=9)
        ax.set(yticks=[0, 1], yticklabels=["R² > 0.99 in all five", "At least one R² ≤ 0.99"],
               xlim=(0, 21), xticks=[0, 5, 10, 15, 20], ylim=(1.55, -.55), xlabel="Number of End fields")
        ax.set_title("A  Early 21-field audit: predictability from base29", loc="left", fontsize=9, weight="bold", pad=7)
        clean_axis(ax, horizontal=True)
        for ax, field, title in [
            (axes[1], "delta_ap_pp", "B  M6 TIME scoring: real3 − zero AP"),
            (axes[2], "delta_event_macro_coverage_pp", "C  M6 TIME scoring: real3 − zero event coverage"),
        ]:
            ax.axvline(0, color="#6b7785", lw=.9, zorder=2)
            for record, offset, color in [(1, -.17, BLUE), (2, .17, ORANGE)]:
                values = effects[effects.record.eq(record)].set_index("mask").loc[names, field].to_numpy()
                positions = np.arange(3)+offset
                ax.barh(positions, values, height=.28, color=color, zorder=3, label=f"test{record}")
                for y, v in zip(positions, values):
                    ax.annotate(f"{v:+.3f}", (v, y), xytext=(3 if v>=0 else -3, 0),
                                textcoords="offset points", ha="left" if v>=0 else "right", va="center", fontsize=8.1)
            low, high = min(0, effects[field].min()), max(0, effects[field].max())
            pad = max(high-low, .1)*.24
            ax.set(yticks=range(3), yticklabels=["Frequency-specific", "Shared", "Strict-independent"],
                   ylim=(2.55, -.55), xlim=(low-pad, high+pad), xlabel="Change (percentage points)")
            ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=7)
            clean_axis(ax, horizontal=True)
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.60, .011), ncol=2,
                   frameon=False, fontsize=8.2)
        save_figure(fig, "overview-hai-report")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    source_manifest = json.loads((EVIDENCE / "overview-source-manifest.json").read_text())
    for entry in source_manifest["files"]:
        assert sha(EVIDENCE / entry["file"]) == entry["sha256"]
    workflow(); swat(); information_and_masks(); swat_report(); hai_report()
    inputs = [EVIDENCE / entry["file"] for entry in source_manifest["files"]]
    inputs += [SWAT / "published_protocol.csv", SWAT / "per_seed.csv",
               ROOT / "experiments/swat/protocol.json", EVIDENCE / "overview-source-manifest.json"]
    scope = {
        "overview-workflow": "Conceptual evidence workflow; separate interventions, not a trained combined architecture.",
        "overview-swat": "Three SWaT seeds 2021/2022/2023; published score and label runs separate from normal-q99 common evaluation. No error bars. PCA one deterministic fit.",
        "overview-hai-information-relations": "Early21-field five-normal-period predictability is distinct from later real3. M6 TIME real-zero effects are descriptive seed2021 estimates, not significance/equivalence claims. Copy effects not merged with zero effects.",
        "overview-swat-report": "6.4-inch print layout of the same SWaT source tables, with 8–9-point body labels. Long scope notes belong in the report caption; no new results.",
        "overview-hai-report": "6.4-inch print layout of the same early21-field and M6 source tables. Three stacked panels, 8–9-point labels. Report caption must state distinct field sets and single seed2021; no new results.",
    }
    manifest = {
        "rendered_on": "2026-10-31", "computation": "Local redraw from saved small scalar tables; no training, inference, raw-data parsing or threshold selection.",
        "source_script_sha256": sha(Path(__file__)),
        "inputs": {str(p.relative_to(ROOT)): {"sha256": sha(p), "bytes": p.stat().st_size} for p in inputs},
        "outputs": {str(p.relative_to(ROOT)): {"sha256": sha(p), "bytes": p.stat().st_size} for p in PRODUCTS},
        "scope": scope,
        "plot_units": "Published ROC/affiliation:0–1. Common AP:percentage points. FPR:percent. M6 differences:percentage points. Redundancy:field counts.",
    }
    (EVIDENCE / "overview-figure-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"figures": 5, "products": len(PRODUCTS), "manifest": str(EVIDENCE / "overview-figure-manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
