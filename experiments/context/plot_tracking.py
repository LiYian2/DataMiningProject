"""Plot saved summary tables; no model fitting, raw-data loading or rescoring."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('package', type=Path, help='Evidence package containing results/context')
    args = parser.parse_args()
    source = args.package / 'results/context'
    output = args.package / 'figures'; output.mkdir(exist_ok=True)
    normal = pd.read_csv(source / 'tracking-if-2021/normal_transfer.csv')
    shifted = pd.read_csv(source / 'tracking-if-2021/perturbation_summary.csv')
    coverage = pd.read_csv(source / 'tracking-coverage-lag/tracking_coverage.csv')
    lags = pd.read_csv(source / 'tracking-coverage-lag/lag_audit.csv')
    models = ['targets', 'commands', 'tracking', 'shuffled', 'noise']
    labels = ['Targets', '+ commands', '+ tracking', '+ shuffled', '+ noise']
    colors = ['#176B91', '#C76636']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), layout='constrained')
    for k, record in enumerate([2, 3]):
        x = np.arange(5)+(k-.5)*.34
        values = normal[normal.period == f'train{record}'].set_index('model').loc[models, 'normal_fpr']*100
        axes[0, 0].bar(x, values, .32, color=colors[k], label=f'Normal train{record}')
        values = shifted.query("record == @record and intervention == 'target' and length == 2048").set_index('model').loc[models, 'new_alarm_coverage']*100
        axes[0, 1].bar(x, values, .32, color=colors[k])
    for ax in axes[0]:
        ax.set_xticks(range(5), labels, rotation=15, ha='right')
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    axes[0, 0].set(title='A  Normal false alarms', ylabel='Point FPR (%)')
    axes[0, 0].legend(frameon=False)
    axes[0, 1].set(title='B  Added sensitivity remains small', ylabel='New alarm coverage (%)')
    axes[0, 1].text(.02, .96, 'All 15 targets; fixed whole-window shifts', transform=axes[0, 1].transAxes, va='top', fontsize=9)
    axes[0, 1].set_ylim(0, 4.5)

    order = ['fit', 'validation', 'threshold', 'train2', 'train3']
    v = coverage.query("valve == 'PCV02'").set_index('period').loc[order]
    std = np.sqrt(np.maximum(0, v.tracking_rmse_pp**2-v.tracking_bias_pp**2))
    axes[1, 0].errorbar(range(5), v.tracking_bias_pp, yerr=std, fmt='o-', capsize=4, color='#176B91')
    axes[1, 0].axhline(0, color='grey', linewidth=.8)
    axes[1, 0].set_xticks(range(5), ['Fit', 'Validation', 'Threshold', 'Train2', 'Train3'])
    axes[1, 0].set(title='C  PCV02 normal tracking offset changes', ylabel='Position − command (percentage points)')
    axes[1, 0].text(.02, .05, 'Mean ± within-period SD, not a confidence interval\nTrain3 command is exactly constant at 12%', transform=axes[1, 0].transAxes, fontsize=9)
    axes[1, 0].set_ylim(-.46, .16)

    valves = ['FCV01', 'FCV02', 'FCV03', 'LCV01', 'PCV01', 'PCV02']
    for k, record in enumerate([2, 3]):
        t = lags[lags.period == f'train{record}']
        zero = t[t.lag_seconds == 0].set_index('valve').loc[valves, 'rmse_pp']
        chosen = t[t.fit_selected].set_index('valve').loc[valves, 'rmse_pp']
        axes[1, 1].bar(np.arange(6)+(k-.5)*.34, (1-chosen/zero)*100, .32, color=colors[k])
    axes[1, 1].set_xticks(range(6), valves, rotation=15, ha='right')
    axes[1, 1].set(title='D  Lag helps dynamics, not the PCV02 offset', ylabel='Tracking RMSE reduction (%)', ylim=(0, 48))
    axes[1, 1].text(.02, .96, 'Lag selected on fit only from 0, 1, 2, 4, 8, 16 s', transform=axes[1, 1].transAxes, va='top', fontsize=9)
    fig.suptitle('Physical relationships help selectively; absolute reliability still matters', fontsize=14)
    for suffix in ['png', 'pdf']:
        fig.savefig(output / f'tracking_features_and_lags.{suffix}', dpi=180)
    plt.close(fig)

    # Transparent post-hoc sensitivity description, not a new selected benchmark.
    cases = pd.read_csv(source / 'tracking-if-2021/all_perturbations.csv')
    valid = cases.query("intervention == 'target' and length == 2048 and target_group == 'valve' and outside_valve_range_fraction == 0")
    valid.groupby(['model','record']).agg(cases=('hit','size'), coverage=('coverage','mean'),
        new_alarm_coverage=('new_alarm_coverage','mean'), hit=('hit','mean')).to_csv(
            args.package / 'tracking_within_bounds_cases.csv')


if __name__ == '__main__':
    main()
