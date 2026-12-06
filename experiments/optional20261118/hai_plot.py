"""Draw all predefined HAI contrasts from the archived paired three-seed AP table."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(source, target):
    with source.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["record"] == "equal_test_records"]
    labels = list(dict.fromkeys(r["contrast"] for r in rows))
    if not labels:
        raise ValueError("Missing equal-record contrasts")
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 8.4))
    colors = ("#1b7983", "#bc6331", "#65579d")
    for ax, choice in zip(axes, ("best", "terminal")):
        for index, label in enumerate(labels):
            selected = sorted((r for r in rows if r["contrast"] == label and r["choice"] == choice),
                              key=lambda r: int(r["seed"]))
            if [int(r["seed"]) for r in selected] != [2021, 3021, 4021]:
                raise ValueError(f"Incomplete paired seeds for {label}")
            values = [float(r["ap_delta"]) for r in selected]
            ax.hlines(index, min(values), max(values), color="#9aa3ab", linewidth=1)
            for value, color, offset in zip(values, colors, (-.16, 0, .16)):
                ax.scatter(value, index+offset, color=color, s=19, zorder=3)
            ax.scatter(mean(values), index, s=36, facecolor="none", edgecolor="#20262b", marker="D", zorder=4)
        ax.axvline(0, color="#434a50", linewidth=.8)
        ax.grid(axis="x", color="#e2e5e7")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_title("Normal-selected best" if choice == "best" else "Terminal at 8,000 updates")
        ax.set_xlabel("Paired AP difference")
    axes[0].set_yticks(range(len(labels)), labels, fontsize=8.3)
    axes[0].invert_yaxis()
    handles = [Line2D([],[],marker="o",ls="",color=c,label=str(s)) for c,s in zip(colors,(2021,3021,4021))]
    handles.append(Line2D([],[],marker="D",ls="",markerfacecolor="none",color="#20262b",label="Three-seed mean"))
    fig.legend(handles=handles, loc="lower center", ncols=4, frameon=False)
    fig.suptitle("Optional HAI comparisons on the two attack records", fontsize=15)
    fig.subplots_adjust(left=.30,right=.98,bottom=.12,top=.91,wspace=.08)
    target.mkdir(parents=True, exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(target/f"hai-paired-ap.{ext}",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    args=parser.parse_args()
    draw(args.source, args.target)
