"""Plot saved small summary tables; never refit, rescore or inspect raw time series."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(root, output):
    cpu, gpu, loc = [root / n for n in ('phase-cpu-v1', 'phase-catch-v1', 'localization-pilot-v1')]
    normal = pd.read_csv(cpu / 'normal.csv').query("period == 'train3'").set_index('arm')
    probes = pd.read_csv(cpu / 'by_arm.csv').query("family == 'target_shift'").set_index('arm')
    gn = pd.read_csv(gpu / 'normal.csv').query("period == 'train3' and scoring == 'time'").iloc[0]
    gp = pd.read_csv(gpu / 'by_score.csv').query("family == 'target_shift' and scoring == 'time'").iloc[0]
    arms = ['catch', 'time_loo', 'shared_real', 'shared_complex', 'frequency_real', 'frequency_complex', 'power_profile']
    labels = ['CATCH (time)', 'Original LOO', 'Shared real', 'Shared complex', 'Frequency real', 'Frequency complex', 'Power profile']
    fpr = [gn.window_fpr] + [normal.loc[a].window_fpr for a in arms[1:]]
    detection = [gp.new_alarm_rate] + [probes.loc[a].new_alarm_rate for a in arms[1:]]
    colors = ['#2463a6'] + ['#86929c'] * 4 + ['#d87920', '#b8c0c7']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), gridspec_kw={'width_ratios': [1, 1, 1.12]})
    for ax, values, title, xlabel, xmax in zip(axes[:2], [fpr, detection],
            ['A  Normal operating shift', 'B  Single-channel timing shift'],
            ['Window false-alarm rate (%)', 'New-alarm rate (%)'], [60, 30]):
        y = np.arange(len(arms)); bars = ax.barh(y, np.array(values) * 100, color=colors, height=.65)
        ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, xmax)
        ax.set_xlabel(xlabel); ax.set_title(title, loc='left', fontweight='bold', fontsize=11)
        ax.grid(axis='x', alpha=.18); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
        ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    lo = pd.read_csv(loc / 'overall.csv').set_index('arm')
    names = ['raw', 'inverse', 'signature', 'rms', 'glrt']; labels = ['Raw energy', 'Full inverse', 'Plain signature', 'RMS scaling', 'GLRT candidate']
    values = [lo.loc[a].joint_hit1 * 100 for a in names]
    bars = axes[2].barh(np.arange(5), values, color=['#86929c'] * 3 + ['#38967c', '#d87920'], height=.65)
    axes[2].set_yticks(np.arange(5), labels); axes[2].invert_yaxis(); axes[2].set_xlim(0, 113)
    axes[2].set_xticks([0, 25, 50, 75, 100]); axes[2].bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    axes[2].set_xlabel('Joint detection + correct top-1 (%)'); axes[2].tick_params(axis='y', length=0)
    axes[2].set_title('C  Attribution at fixed alarms', loc='left', fontweight='bold', fontsize=11)
    axes[2].grid(axis='x', alpha=.18); axes[2].set_axisbelow(True)
    fig.suptitle('Timing and attribution expose different reliability limits', fontsize=15, fontweight='bold', y=.99)
    fig.text(.015, .025, 'A/B: new window q95 contract; 61 normal windows / 480 timing cases. C: unchanged old point-q99 detector; 600 development cases.\n'
             'All cases retained. Synthetic circular shifts are not real clock faults. RMS and GLRT tie on the primary attribution metric.', fontsize=9, color='#424c54')
    fig.tight_layout(rect=(0, .13, 1, .93), w_pad=2.3)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'timing-and-attribution.{suffix}', dpi=180, bbox_inches='tight')
    svg = output / 'timing-and-attribution.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)
    if (root / 'localization-stress-v1').exists():
        plot_stress(root / 'localization-stress-v1', output)


def plot_stress(source, output):
    table = pd.read_csv(source / 'by_family.csv').set_index(['arm', 'family'])
    pair = pd.read_csv(source / 'paired_summary.csv').set_index('arm')
    families = ['single_bias', 'flatline', 'dropout']; labels = ['Bias\n480 cases', 'Flatline\n60 cases', 'Mean replacement\n60 cases']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
    x = np.arange(3)
    for i, (arm, label, color) in enumerate([('raw', 'Raw energy', '#86929c'), ('rms', 'RMS scaling', '#38967c'), ('glrt', 'GLRT', '#d87920')]):
        values = [table.loc[(arm, family)].joint_hit1 * 100 for family in families]
        bars = axes[0].bar(x + (i-1)*.24, values, width=.23, color=color, label=label)
        axes[0].bar_label(bars, fmt='%.1f', padding=12 if arm == 'glrt' else 3, fontsize=8)
    axes[0].set_xticks(x, labels); axes[0].set_ylim(0, 43); axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[0].set_title('A  Attribution gains transfer', loc='left', fontweight='bold', fontsize=11)
    axes[0].set_ylabel('Joint detection + correct top-1 (%)')
    for offset, field, label, color in [(-.17, 'detection_rate', 'Any point detected', '#2463a6'),
                                      (.17, 'mean_event_coverage', 'Mean internal coverage', '#92b7d2')]:
        values = [table.loc[('raw', family)][field] * 100 for family in families]
        bars = axes[1].bar(x+offset, values, width=.32, color=color, label=label)
        axes[1].bar_label(bars, fmt='%.1f', padding=3, fontsize=9)
    axes[1].set_xticks(x, labels); axes[1].set_ylim(0, 58); axes[1].legend(frameon=False, fontsize=8, loc='upper left')
    axes[1].set_title('B  Detection still limits coverage', loc='left', fontweight='bold', fontsize=11)
    axes[1].set_ylabel('Rate (%) — fixed detector for every arm')
    names = ['raw', 'inverse', 'signature', 'glrt', 'rms']
    bars = axes[2].barh(np.arange(5), [pair.loc[a].joint_both_actual2*100 for a in names],
                        color=['#86929c']*3+['#d87920', '#38967c'], height=.65)
    axes[2].set_yticks(np.arange(5), ['Raw energy', 'Full inverse', 'Plain signature', 'GLRT', 'RMS scaling'])
    axes[2].invert_yaxis(); axes[2].set_xlim(0, 43); axes[2].bar_label(bars, fmt='%.1f', padding=4, fontsize=9)
    axes[2].set_title('C  Two changed variables', loc='left', fontweight='bold', fontsize=11)
    axes[2].set_xlabel('Joint detection + both in top-2 (%)')
    for ax in axes:
        ax.set_axisbelow(True); ax.grid(axis='x' if ax is axes[2] else 'y', alpha=.18)
        ax.tick_params(axis='y', length=0)
    fig.suptitle('A useful attribution change does not repair missed anomalies', fontsize=15, fontweight='bold', y=.99)
    fig.text(.015, .025, 'New frozen development stress: 600 single-variable + 120 paired-variable cases; all denominators include missed events.\n'
             'Original point-q99 detector and all weights unchanged. The 112 context-fault cases have no target-only cause label and are reported separately.',
             fontsize=9, color='#424c54')
    fig.tight_layout(rect=(0, .13, 1, .93), w_pad=2.3)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'localization-stress.{suffix}', dpi=180, bbox_inches='tight')
    svg = output / 'localization-stress.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.results, args.output)
