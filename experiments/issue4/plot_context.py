"""Plot both controller-minus-copy effects with a common AP scale and all paired seeds."""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/issue4-mpl-"+str(os.getpid()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from base import OUT, SEEDS, read, receipt, rows, save, sha


def main():
    machine = receipt()
    source = OUT/"industrial-v1/evaluation"
    assert read(source/"arithmetic_audit.json")["all_pass"]
    path = source/"contrasts.csv"
    contrasts = [r for r in rows(path) if r["metric"]=="ap"]
    assert len(contrasts)==6
    out = OUT/"industrial-v1/figure"
    out.mkdir(exist_ok=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.linewidth":.65})
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(7.8,3.45))
    colors = ("#1a5f78","#a64b17","#755091")
    for r,ax in enumerate(axes,1):
        ax.axhline(0,color="#59666a",lw=.85,ls="--")
        ax.grid(axis="y",color="#e3e9e8",lw=.65)
        ax.set_axisbelow(True)
        for i,s in enumerate(SEEDS):
            point = next(x for x in contrasts if int(x["record"])==r and int(x["seed"])==s)
            ax.plot([0,1],[float(point["D_visible"]),float(point["D_hidden"])],
                    lw=1.6,marker=("o","s","D")[i],ms=5.3,color=colors[i],label=str(s))
        ax.set_xticks([0,1],["Target visible","Target hidden"])
        ax.set_xlim(-.29,1.29)
        ax.set_title(f"HAI test {r}",loc="left",fontweight="bold")
        ax.tick_params(length=0,pad=5)
    axes[0].set_ylabel("Controller minus copy (AP)")
    lo,hi = axes[0].get_ylim()
    shared = max(abs(lo),abs(hi),.001)
    for a in axes:
        a.set_ylim(-shared,shared)
    fig.legend(*axes[0].get_legend_handles_labels(),title="Paired training seed",
               loc="upper center",bbox_to_anchor=(.52,1.02),ncol=3,frameon=False,
               handlelength=1.4,columnspacing=1.4)
    fig.subplots_adjust(left=.12,right=.97,bottom=.16,top=.75,wspace=.23)
    image = out/"controller-effects.png"
    fig.savefig(image,dpi=210,facecolor="white")
    plt.close(fig)
    save(out/"receipt.json",dict(**machine,source_sha256=sha(path),figure_sha256=sha(image)))


if __name__ == "__main__":
    main()
