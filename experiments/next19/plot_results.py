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
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.results, args.output)
