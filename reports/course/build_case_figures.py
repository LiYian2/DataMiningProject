"""Print-size case figures from a completed, hash-verified CPU evidence package.

This redraws saved small CSVs. It never calls a model, reads raw time series,
selects another case, or changes the frozen inspection analysis.

Run after experiments/inspection_cases/evidence/cpu-v2 is populated:
    python reports/course/build_case_figures.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_TABLES = ROOT / "experiments/inspection_cases/evidence/cpu-v2"
COLORS = {"observed": "#263238", "catch": "#007c91", "loo": "#c46526",
          "rms": "#8064a2", "sample_t": "#42667a", "report_q": "#8e3b46"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_inputs(folder):
    """Require real completed outputs; pending or failed packages cannot render."""
    status_path, manifest_path = folder / "status.json", folder / "manifest.json"
    if not status_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Completed inspection package is not present: {folder}")
    status = json.loads(status_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert status["status"] == manifest["status"] == "COMPLETED", "Do not plot incomplete results."
    names = ["case_selection.json", "case-A102-seed2021.csv", "case-A233-seed2021.csv",
             "train4-pcv02-display60.csv", "train4-pcv02-blocks.csv", "normal_metadata.json"]
    hashes = {}
    for name in names:
        path = folder / name
        digest = sha(path)
        assert digest == manifest["output_sha256"][name], f"Changed source table: {name}"
        hashes[name] = digest
    return hashes


def save(fig, destination, stem):
    products = []
    for extension in ("png", "pdf"):
        path = destination / f"{stem}.{extension}"
        fig.savefig(path, dpi=200, facecolor="white", metadata={"Creator": "CATCH project"})
        products.append({"file": str(path), "sha256": sha(path), "bytes": path.stat().st_size})
    plt.close(fig)
    return products


def clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.16)
    ax.set_axisbelow(True)


def case_figure(folder, destination, case):
    frame = pd.read_csv(folder / f"case-{case['attack_id']}-seed2021.csv", float_precision="round_trip")
    a, b = int(case["start_index"]), int(case["end_exclusive"])
    sample = frame.sample_index.to_numpy()
    assert len(sample) > 1 and np.all(np.diff(sample) == 1)
    assert np.array_equal(frame.seconds_from_event_start.to_numpy(), sample-a)
    assert np.array_equal(frame.annotated_event.to_numpy(), (sample >= a) & (sample < b))
    assert frame.catch_threshold.nunique() == frame.loo_threshold.nunique() == 1
    assert frame.catch_threshold.iloc[0] > 0 and frame.loo_threshold.iloc[0] > 0
    x = (sample-a)/60
    duration = (b-a)/60
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 6.5), sharex=True)
    fig.subplots_adjust(left=.15, right=.97, top=.90, bottom=.20, hspace=.37)
    fig.suptitle(f"{case['attack_id']}: {case['target']} (fixed seed 2021)",
                 x=.15, ha="left", y=.975, fontsize=10, weight="bold")
    for col, label, color in [
        ("observed_fit_sd", "Observed", COLORS["observed"]),
        ("catch_prediction_fit_sd", "CATCH", COLORS["catch"]),
        ("loo_prediction_fit_sd", "LOO", COLORS["loo"]),
    ]:
        assert np.isfinite(frame[col]).all()
        axes[0].plot(x, frame[col], label=label, color=color, lw=1)
    axes[0].set_ylabel("Target (fixed fit SD)")
    axes[0].set_title("A  Observation and predictions", loc="left", fontsize=9, weight="bold", pad=7)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.005), borderaxespad=0,
                   ncol=3, frameon=False, fontsize=8, columnspacing=1, handlelength=1.7)

    for prefix, label, color in [("catch", "CATCH", COLORS["catch"]), ("loo", "LOO", COLORS["loo"])]:
        ratio = frame[f"{prefix}_score"] / frame[f"{prefix}_threshold"]
        assert np.isfinite(ratio).all() and (ratio >= 0).all()
        axes[1].plot(x, ratio, color=color, lw=1, label=label)
    axes[1].axhline(1, color="#263238", ls="--", lw=.8, label="Threshold")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("Score / threshold")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("B  Frozen scores", loc="left", fontsize=9, weight="bold", pad=7)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.005), borderaxespad=0,
                   frameon=False, ncol=3, fontsize=8, columnspacing=1, handlelength=1.7)

    for column, label, color in [
        ("catch_raw_rank", "CATCH raw", COLORS["catch"]),
        ("loo_raw_rank", "LOO raw", COLORS["loo"]),
        ("loo_fit_rms_rank", "LOO RMS", COLORS["rms"]),
    ]:
        assert frame[column].between(1, 15).all()
        axes[2].step(x, frame[column], where="post", color=color, lw=.9, label=label)
    axes[2].set(ylim=(15.5, .5), yticks=[1, 3, 5, 10, 15], ylabel="Target rank (1 = best)",
                xlabel="Minutes from annotated event start")
    axes[2].set_title("C  Trailing-64 target ranks", loc="left", fontsize=9, weight="bold", pad=7)
    rank_handles, rank_labels = axes[2].get_legend_handles_labels()
    fig.legend(rank_handles, rank_labels, loc="lower center", bbox_to_anchor=(.56, .091),
               ncol=3, frameon=False, fontsize=8, columnspacing=1, handlelength=1.7)

    first, available = case["seed2021_first_positive_index"], case["seed2021_available_index"]
    for axis in axes:
        axis.axvspan(0, duration, color="#b9bfc5", alpha=.22, zorder=0)
        axis.set_xlim(x[0], x[-1])
        clean_axis(axis)
    if first is not None:
        assert available is not None and available == (first//2048)*2048+2047
        assert a <= first < b and available >= first and available in sample
        t, q = (first-a)/60, (available-a)/60
        for axis in axes:
            axis.axvline(t, color=COLORS["sample_t"], ls=":", lw=1)
            axis.axvline(q, color=COLORS["report_q"], ls="--", lw=1)
        axes[1].annotate("", xy=(q, .87), xytext=(t, .87), xycoords=("data", "axes fraction"),
                         arrowprops={"arrowstyle": "<->", "color": COLORS["report_q"], "lw": .8})
        axes[1].text(.02, .98, f"t → q: {available-first:,} s window wait", transform=axes[1].transAxes,
                     va="top", fontsize=8, bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none", "pad": 1.5})
        for clock_x, letter, color in [(t, "t", COLORS["sample_t"]), (q, "q", COLORS["report_q"])]:
            axes[1].text(clock_x, .81, letter, transform=axes[1].get_xaxis_transform(),
                         ha="center", va="top", color=color, weight="bold", fontsize=9,
                         bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none", "pad": 1})
        current = frame.loc[frame.sample_index.eq(available)].iloc[0]
        for column, color in [("loo_raw_rank", COLORS["loo"]), ("loo_fit_rms_rank", COLORS["rms"])]:
            axes[2].scatter(q, current[column], s=24, marker="D", color=color, zorder=5)
    else:
        assert available is None
        axes[1].text(.02, .98, "No positive CATCH sample in this event", transform=axes[1].transAxes,
                     va="top", fontsize=8)
    fig.text(.15, .065, "Gray: annotated event.  t: first positive sample.  q: score available.", fontsize=8)
    fig.text(.15, .035, "Diamonds: current LOO ranks at q. CATCH reconstruction is offline.", fontsize=8)
    return save(fig, destination, f"case-{case['attack_id']}-report")


def normal_figure(folder, destination):
    timeline = pd.read_csv(folder / "train4-pcv02-display60.csv", float_precision="round_trip")
    blocks = pd.read_csv(folder / "train4-pcv02-blocks.csv", float_precision="round_trip")
    metadata = json.loads((folder / "normal_metadata.json").read_text())
    assert len(blocks) == 8 and blocks.block.tolist() == list(range(8))
    assert metadata["points"] == 196608 and metadata["normal_thresholds_unchanged"]
    assert timeline.start.iloc[0] == blocks.start.iloc[0] == 0
    assert timeline.end.iloc[-1] == blocks.end.iloc[-1] == metadata["points"]
    assert np.array_equal(timeline.start.iloc[1:].to_numpy(), timeline.end.iloc[:-1].to_numpy())
    assert np.array_equal(blocks.start.iloc[1:].to_numpy(), blocks.end.iloc[:-1].to_numpy())
    assert timeline.points.sum() == metadata["points"]
    hours = metadata["hours"]
    centers = (timeline.start+timeline.end)/7200
    edges = np.r_[blocks.start.iloc[0], blocks.end.to_numpy()]/3600
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.7), sharex=True)
    fig.subplots_adjust(left=.16, right=.97, top=.88, bottom=.15, hspace=.42)
    fig.suptitle(f"PCV02 normal transfer: all {hours:.2f} h", x=.16, ha="left", y=.97,
                 fontsize=10, weight="bold")
    axes[0].fill_between(centers, timeline.observed_min, timeline.observed_max,
                         color=COLORS["observed"], alpha=.15, label="Observed range")
    axes[0].plot(centers, timeline.observed_mean, color=COLORS["observed"], lw=.9, label="Observed")
    axes[0].plot(centers, timeline.predicted_mean, color=COLORS["loo"], lw=.9, label="LOO predicted")
    axes[0].set_ylabel("Valve position (%)")
    axes[0].set_title("A  Disjoint 60 s display summaries", loc="left", fontsize=9, weight="bold", pad=7)
    axes[0].legend(loc="best", frameon=False, ncol=3, fontsize=8, columnspacing=.8, handlelength=1.6)
    for column, label, color in [("loo_fpr", "LOO", COLORS["loo"]), ("catch_fpr", "CATCH", COLORS["catch"])]:
        assert blocks[column].between(0, 1).all()
        axes[1].stairs(100*blocks[column].to_numpy(), edges, baseline=None, color=color, lw=1.2, label=label)
        axes[1].scatter((blocks.start+blocks.end)/7200, 100*blocks[column], color=color, s=17, zorder=3)
    for ax in axes:
        for edge in edges[1:-1]:
            ax.axvline(edge, color="#8e969b", lw=.6, ls=":")
        ax.set_xlim(0, hours)
        clean_axis(ax)
    axes[1].set(ylim=(-2, 105), yticks=[0, 25, 50, 75, 100], ylabel="Normal points alarmed (%)",
                xlabel="Hours from train4 start")
    axes[1].set_title("B  Fixed-threshold FPR in eight equal blocks", loc="left", fontsize=9, weight="bold", pad=7)
    axes[1].legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    fig.text(.16, .035, "All blocks retained; no recentering, refitting or threshold updates.", fontsize=8)
    return save(fig, destination, "normal-pcv02-report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    hashes = checked_inputs(args.tables)
    selection = json.loads((args.tables / "case_selection.json").read_text())
    assert selection["selection_uses_outcomes"] is False and selection["figure_seed"] == 2021
    cases = selection["cases"]
    assert [c["attack_id"] for c in cases] == ["A102", "A233"]
    assert [c["selection_rule"] for c in cases] == ["earliest eligible", "longest eligible"]
    args.figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8.3, "axes.labelsize": 8.3,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        products = []
        for case in cases:
            products.extend(case_figure(args.tables, args.figures, case))
        products.extend(normal_figure(args.tables, args.figures))
    assert hashes == checked_inputs(args.tables), "Inputs changed during plotting."
    print(json.dumps({"source_sha256": sha(Path(__file__)), "input_sha256": hashes,
                      "products": products, "model_calls": 0, "new_case_selection": False}, indent=2))


if __name__ == "__main__":
    main()
