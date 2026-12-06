"""Publication-sized vector figures from the frozen CSV outputs, no data fitting."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/dm-operating-envelope-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLES = {'offline2048': ('CATCH / 2048 s', '#0072B2', 'o', '-'),
          'stream128': ('CATCH / 128 s', '#D55E00', 's', '--'),
          'loo': ('LOO / 1 s', '#009E73', '^', '-.')}


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none', 'axes.labelsize': 9})
    summary = pd.read_csv(source/'summary.csv')
    normal = pd.read_csv(source/'normal_burden.csv')
    deadlines = pd.read_csv(source/'deadlines.csv')
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.3), layout='constrained')
    for method, (label, color, marker, line) in STYLES.items():
        part = deadlines[(deadlines.method == method) & (deadlines.alpha == .01)]
        axes[0, 0].plot(part.deadline_seconds, part.available_events, color=color, marker=marker,
                        linestyle=line, label=label, markersize=4)
        frontier = summary[summary.method == method].merge(
            normal[(normal.method == method) & (normal.period == 'train4')], on=['method', 'alpha'])
        axes[0, 1].plot(frontier.point_fpr*100, frontier.timely, color=color, marker=marker,
                        linestyle=line, markersize=4)
        anchor = frontier[frontier.alpha == .01]
        axes[0, 1].scatter(anchor.point_fpr*100, anchor.timely, s=90, facecolors='none', edgecolors=color, linewidths=1.5)
        axes[1, 0].plot(frontier.alpha*100, frontier.timely, color=color, marker=marker,
                        linestyle=line, markersize=4)
    axes[0, 0].set(xlabel='Response deadline from onset (s; symlog)', ylabel='Timely events / 52',
                    ylim=(-1, 53), title='a  Original q99; release before event end')
    axes[0, 0].set_xscale('symlog', linthresh=30)
    axes[0, 0].set_xlim(0, 2300)
    axes[0, 0].set_xticks([0, 60, 300, 2048], ['0', '60', '300', '2048'])
    axes[0, 0].legend(fontsize=8, loc='upper left')
    axes[0, 1].set(xlabel='Train4 point false-positive rate (%)', ylabel='Timely events / 52',
                    ylim=(-1, 53), xlim=(0, max(30, normal[normal.period == 'train4'].point_fpr.max()*105)),
                    title='b  All five budgets; ring = original q99')
    axes[1, 0].set(xlabel='Nominal calibration point budget (%; log)', ylabel='Timely events / 52',
                    ylim=(-1, 53), title='c  Sensitivity; no budget selected')
    axes[1, 0].set_xscale('log')
    axes[1, 0].set_xticks([.1, .5, 1, 2, 5], ['0.1', '0.5', '1', '2', '5'])
    periods = ['validation1', 'validation2', 'train3', 'train4']
    positions = np.arange(len(periods))
    for i, (method, (label, color, marker, line)) in enumerate(STYLES.items()):
        part = normal[(normal.method == method) & (normal.alpha == .01)].set_index('period').loc[periods]
        axes[1, 1].plot(positions, part.positive_reports_per_hour, color=color, marker=marker, linestyle=line, label=label)
    axes[1, 1].set_xticks(positions, ['Val1', 'Val2', 'Train3', 'Train4'])
    axes[1, 1].set_yscale('log')
    axes[1, 1].set(ylabel='Positive reports / normal hour (log)', ylim=(.5, 1500),
                    xlabel='Separate normal periods; no cross-run merging',
                    title='d  Original q99; report load, not episodes')
    for ax in axes.flat:
        ax.grid(axis='y', color='.9', linewidth=.5)
        ax.set_axisbelow(True)
    for suffix in ('pdf', 'png', 'svg'):
        fig.savefig(out/f'operating-envelope.{suffix}', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.0), layout='constrained')
    primary = summary[summary.alpha == .01].set_index('method')
    for i, (method, (label, color, _, _)) in enumerate(STYLES.items()):
        row = primary.loc[method]
        for j, (column, hatch, kind) in enumerate([('detected', '//', 'Offline event hit'),
                                                   ('clock_possible', '..', 'Report-clock ceiling'),
                                                   ('timely', '', 'Actually timely')]):
            x = i + (j-1)*.23
            value = int(row[column])
            ax.bar(x, value, width=.22, color=color if j==2 else 'white', edgecolor=color,
                   hatch=hatch, label=kind if i==0 else None)
            ax.text(x, value+.6, str(value), ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(3), [s[0] for s in STYLES.values()])
    ax.set(ylabel='Events / 52', ylim=(0, 58))
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.2), ncol=3, fontsize=8, frameon=False)
    for suffix in ('pdf', 'png', 'svg'):
        fig.savefig(out/f'clock-ceiling.{suffix}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
