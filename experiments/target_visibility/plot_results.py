"""Offline report figures from the complete, saved target-visibility CSVs.

Usage (from the repository root, after the formal run finishes):
  python experiments/target_visibility/plot_results.py \
      --evidence results/target_visibility/FORMAL_RUN --out figures/target_visibility

The output directory must be new. No model, checkpoint, generator, or experiment
module is imported. Missing or duplicate cells fail rather than being omitted.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
from collections import Counter
from pathlib import Path


# These are design constants from the frozen protocol, never measured outcomes.
CONDITIONS = ("positive", "negative", "mixed")
ARMS = ("visible_fixed", "hidden_fixed")
SEEDS = (141111, 142222, 143333)
METRICS = (
    ("all4_ap", "A  Average precision\nall4 joint score (primary)"),
    ("pair01_ap", "B  Average precision\npair01 joint score (secondary)"),
    ("validation_all4_mse", "C  Normal validation MSE\nall4 channels"),
    ("validation_pair01_mse", "D  Normal validation MSE\npair01 channels"),
    ("prediction_follow_gain", "E  Prediction-follow gain\nrelation-flip intervention"),
    ("residual_response_ratio", "F  Residual-response ratio\nrelation-flip intervention"),
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_csv(evidence, relative, sources):
    path = evidence / relative
    sources[relative] = digest(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return [(line, row) for line, row in enumerate(rows, start=2)]


def cell(row, arm_key="arm"):
    return row["condition"], row[arm_key], int(row["replicate"])


def expected_cells():
    return {(condition, arm, seed) for condition in CONDITIONS
            for arm in ARMS for seed in SEEDS}


def index_complete(rows, label, arm_key="arm"):
    result = {}
    for line, row in rows:
        key = cell(row, arm_key)
        if key in result:
            raise ValueError(f"Duplicate {label} cell: {key}")
        result[key] = (line, row)
    expected = expected_cells()
    if set(result) != expected:
        raise ValueError(f"Incomplete/unexpected {label} cells; "
                         f"missing={sorted(expected - set(result))}; "
                         f"extra={sorted(set(result) - expected)}")
    return result


def load_inputs(evidence):
    """Keep unrounded source values and their CSV coordinates in a tidy table."""
    sources = {}
    training = index_complete(read_csv(evidence, "training.csv", sources), "training")
    metric_rows = read_csv(evidence, "metrics.csv", sources)
    diagnostics = index_complete(
        read_csv(evidence, "diagnostics.csv", sources), "diagnostics")
    ap_indices = {}
    for name, form in (("all4_ap", "joint"), ("pair01_ap", "pair_joint")):
        selected = [(line, row) for line, row in metric_rows
                    if row["method"] in ARMS and row["family"] == "relation_flip"
                    and row["form"] == form]
        ap_indices[name] = index_complete(selected, name, "method")

    inputs = []

    def append(metric, key, row, column, relative, line):
        raw = row[column]
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {relative}:{line}:{column}")
        if metric.endswith("_ap") and not 0 <= value <= 1:
            raise ValueError(f"AP outside [0, 1]: {key}, {metric}")
        if ("mse" in metric or metric == "residual_response_ratio") and value < 0:
            raise ValueError(f"Negative {metric}: {key}")
        fit = training[key][1]
        inputs.append(dict(metric=metric, condition=key[0], arm=key[1],
                           replicate=key[2], value=raw,
                           source_file=relative, source_line=line,
                           source_column=column, source_sha256=sources[relative],
                           selected_epoch=fit["selected_epoch"],
                           stop_reason=fit["stop_reason"]))

    for condition in CONDITIONS:
        for arm in ARMS:
            for seed in SEEDS:
                key = condition, arm, seed
                fit = training[key][1]
                for metric, index in ap_indices.items():
                    line, row = index[key]
                    append(metric, key, row, "ap", "metrics.csv", line)

                # Both errors come from the SAME checkpoint, selected by all4
                # validation MSE. Never use pair01's independently best epoch.
                relative = f"fit-{seed}-{condition}-{arm}/history.csv"
                history = read_csv(evidence, relative, sources)
                selected_epoch = int(fit["selected_epoch"])
                selected = [(line, row) for line, row in history
                            if int(row["epoch"]) == selected_epoch]
                if len(selected) != 1 or selected_epoch < 1:
                    raise ValueError(f"Invalid selected epoch: {key}, {selected_epoch}")
                line, row = selected[0]
                if cell(row) != key:
                    raise ValueError(f"History cell mismatch: {relative}:{line}")
                if not math.isclose(float(row["validation_mse"]),
                                    float(fit["validation_mse"]),
                                    rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"Selected checkpoint MSE mismatch: {key}")
                append("validation_all4_mse", key, row, "validation_mse", relative, line)
                append("validation_pair01_mse", key, row, "validation_pair_mse", relative, line)

                line, row = diagnostics[key]
                for metric in ("prediction_follow_gain", "residual_response_ratio"):
                    append(metric, key, row, metric, "diagnostics.csv", line)

    if len(inputs) != len(METRICS) * len(expected_cells()):
        raise ValueError("Unexpected number of plotting inputs")
    return inputs, training, sources


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(inputs, training, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 10,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "text.usetex": False,
    })
    values = {(r["metric"], r["condition"], r["arm"], int(r["replicate"])):
              float(r["value"]) for r in inputs}
    colors = {"visible_fixed": "#0072B2", "hidden_fixed": "#D55E00"}
    offsets = {"visible_fixed": -.18, "hidden_fixed": .18}
    markers, jitter = ("o", "s", "^"), (-.035, 0, .035)
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 10.0))
    summaries = []
    for ax, (metric, ylabel) in zip(axes.flat, METRICS):
        extrema = []
        for position, condition in enumerate(CONDITIONS):
            for j, seed in enumerate(SEEDS):
                pair = [values[metric, condition, arm, seed] for arm in ARMS]
                ax.plot([position + offsets[arm] + jitter[j] for arm in ARMS],
                        pair, color="#999999", lw=.65, alpha=.55, zorder=1)
            for arm in ARMS:
                sample = np.array([values[metric, condition, arm, seed] for seed in SEEDS])
                mean, sd = float(sample.mean()), float(sample.std(ddof=1))
                summaries.append(dict(metric=metric, condition=condition, arm=arm,
                                      n=len(sample), mean=mean, sample_sd=sd))
                extrema.extend([*sample, mean - sd, mean + sd])
                x = position + offsets[arm]
                ax.errorbar(x, mean, yerr=sd, fmt="D", color=colors[arm],
                            markerfacecolor="white", markeredgewidth=1.4,
                            markersize=6, capsize=4, elinewidth=1.5, zorder=4)
                for j, seed in enumerate(SEEDS):
                    plateau = training[condition, arm, seed][1]["stop_reason"] == "dual_validation_plateau"
                    ax.scatter(x + jitter[j], sample[j], marker=markers[j], s=24,
                               facecolor=colors[arm] if plateau else "white",
                               edgecolor=colors[arm], linewidth=.9, zorder=3)
        if metric.endswith("_ap"):
            ax.axhline(.5, color="#777777", ls=":", lw=.85, zorder=0)
            ax.set_ylim(min(-.035, min(extrema) - .025), max(1.035, max(extrema) + .025))
            ax.set_yticks([0, .25, .5, .75, 1])
        elif "mse" in metric:
            # Keep the complete sample-SD interval; it may extend below zero.
            ax.set_ylim(min(0, min(extrema)), max(extrema) * 1.12 + 1e-12)
        else:
            # No clipping to [0, 1]: both response statistics can exceed one.
            lo, hi = min(0, min(extrema)), max(1, max(extrema))
            pad = max(hi - lo, .1) * .08
            ax.set_ylim(lo - pad, hi + pad)
            ax.axhline(0, color="#999999", ls=":", lw=.7, zorder=0)
            ax.axhline(1, color="#999999", ls=":", lw=.7, zorder=0)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-.55, 2.55)
        ax.set_xticks(range(3), ["Positive\n(+ / +)", "Negative\n(- / -)", "Mixed\n(+ / -)"])
        ax.grid(axis="y", color="#E7E7E7", lw=.6)
        ax.set_axisbelow(True)

    handles = [Line2D([], [], color=colors[arm], marker="D", lw=0,
                      label=label, markersize=6)
               for arm, label in zip(ARMS, ("Target visible", "Target hidden"))]
    handles += [Line2D([], [], color="#555555", marker=marker, lw=0,
                       label=f"Paired seed {seed}", markersize=4)
                for seed, marker in zip(SEEDS, markers)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, .055),
               ncol=5, frameon=False, fontsize=8.5, handletextpad=.4, columnspacing=1.2)
    fig.text(.5, .036, "Diamonds and whiskers: mean ± sample SD; n = 3 paired data/training replicates per cell.",
             ha="center", fontsize=9)
    fig.text(.5, .017, "Thin lines pair seeds. Open seed markers denote fits that did not reach the dual-validation plateau.",
             ha="center", fontsize=8.5)
    fig.subplots_adjust(left=.12, right=.985, top=.985, bottom=.13, hspace=.38, wspace=.40)
    fig.savefig(out / "target_visibility.png", dpi=300, facecolor="white")
    fig.savefig(out / "target_visibility.pdf", facecolor="white",
                metadata={"Title": "Target visibility diagnostic", "CreationDate": None, "ModDate": None})
    plt.close(fig)
    return summaries, {"matplotlib": matplotlib.__version__, "numpy": np.__version__}


def caption(training):
    stops = Counter(row["stop_reason"] for _, row in training.values())
    stop_text = ", ".join(f"{reason}: {count}/18" for reason, count in sorted(stops.items()))
    return (
        "Target visibility under a fixed true relation graph and matched fixed-target normalization. "
        "All three sign conditions, both arms, and all three paired data/training seeds are shown. "
        "Diamonds and whiskers show mean ± sample SD (ddof=1), n=3 fits per condition and arm; "
        "the smaller symbols are individual seeds, linked across arms. SD describes between-fit variation, "
        "not a confidence interval. A: relation-flip average precision (AP), all4 joint score (primary). "
        "B: relation-flip AP, pair01 joint score (prespecified descriptive secondary). "
        "The dotted AP reference is 0.5, the equal normal/anomaly prevalence. "
        "C–D: normal validation MSE over all4 or pair01, both evaluated at the same checkpoint "
        "selected by the lowest all4 validation MSE, not the independently best pair01 epoch. "
        "E: prediction-follow gain, the per-window inner product of input change and prediction change "
        "divided by squared input-change norm, averaged over relation-flip windows. "
        "F: residual-response ratio, the per-window norm of input change minus prediction change "
        "divided by input-change norm, averaged over the same windows. Both diagnostics use all4 channels. "
        "Gain 1 corresponds to complete projected following of the input change; ratio 0 corresponds "
        "to unchanged residuals. These statistics can exceed 1 and are not clipped. "
        "For the hidden arm under this single-channel intervention, gain 0 and residual ratio >=1 "
        "are structural consequences of own-target invariance, not independent mechanism evidence. "
        "Open seed markers identify non-plateau fits; they remain in every summary. "
        f"Training termination counts: {stop_text}. "
        "These panels summarize the relation-flip diagnostic; they do not summarize every anomaly/control family.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", "--run", type=Path, required=True,
                        help="Completed formal-run directory containing metrics/training/diagnostics CSVs")
    parser.add_argument("--out", type=Path, required=True, help="New output directory (existing paths are refused)")
    args = parser.parse_args()
    evidence, out = args.evidence.resolve(), args.out.resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    inputs, training, sources = load_inputs(evidence)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "figure_input.csv", inputs)
    summaries, versions = render(inputs, training, out)
    write_csv(out / "figure_summary.csv", summaries)
    (out / "caption.txt").write_text(caption(training), encoding="utf-8")
    shutil.copyfile(Path(__file__).resolve(), out / "plot_results.py")
    manifest = dict(
        evidence=str(evidence), source_csv_sha256=sources,
        design=dict(conditions=CONDITIONS, arms=ARMS, paired_seeds=SEEDS,
                    n_per_cell=3, fits=18, uncertainty="sample SD, ddof=1",
                    primary="all4 joint AP", secondary="pair01 joint AP",
                    anomaly_family="relation_flip", validation_epoch="all4-selected checkpoint"),
        python=platform.python_version(), versions=versions,
        artifact_sha256={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()},
    )
    (out / "plot_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote all 18 cells, six panels and {len(inputs)} unrounded plotting inputs to {out}")


if __name__ == "__main__":
    main()
