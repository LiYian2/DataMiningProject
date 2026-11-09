"""Static scientific figures from archived CPU-pilot tables; no model execution."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data import CONFIG

METHODS = ['released', 'frequency', 'shared', 'independent', 'all_open', 'oracle_mask',
           'channel_power', 'band_ridge', 'pooled_ridge', 'known_relation']
LABELS = ['CATCH: released mask', 'CATCH: per-patch mask', 'CATCH: shared mask',
          'CATCH: independent', 'CATCH: all open', 'CATCH: true mask*',
          'Marginal power', 'Separate-band ridge', 'Pooled-band ridge', 'Known relation*']
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#444444']
STYLES = ['-', '--', ':', '-.', (0, (5, 2, 1, 2)), (0, (2, 2))]


def save(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=180, facecolor='white')
    fig.savefig(out/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def numbers(rows, key):
    return np.array([float(row[key]) for row in rows])


def main(evidence, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    summary = read_csv(evidence/'summary.csv')
    selected = {(row['method'], row['family']): row for row in summary if row['form'] in ('joint', 'score')}
    fig, axs = plt.subplots(1, 2, figsize=(9, 5.8), sharey=True)
    y = np.arange(len(METHODS))
    for band, offset, color, marker in [('low', -.13, COLORS[0], 'o'), ('high', .13, COLORS[1], 's')]:
        rows = [selected[(method, f'{band}_phase90')] for method in METHODS]
        for ax, metric in zip(axs, ['ap', 'alarm_fraction']):
            ax.errorbar(numbers(rows, metric+'_mean'), y+offset, xerr=numbers(rows, metric+'_sd'),
                        fmt=marker, ms=4, color=color, capsize=2, lw=1, label=f'{band.title()}-band 90°')
    clean = [selected[(method, 'clean')] for method in METHODS]
    axs[1].errorbar(numbers(clean, 'alarm_fraction_mean'), y+.32, xerr=numbers(clean, 'alarm_fraction_sd'),
                    fmt='x', ms=4, color='#333333', capsize=2, lw=1, label='Clean false alarms')
    axs[0].axvline(.5, c='#888888', lw=.8, ls='--')
    axs[0].set(xlabel='Average precision (AP)', title='A  Relation anomalies vs. paired clean records')
    axs[1].set(xlabel='Alarm fraction', title='B  Frozen normal-calibration thresholds')
    axs[0].set_yticks(y, LABELS)
    axs[0].invert_yaxis()
    for ax in axs:
        ax.set_xlim(-.025, 1.04)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.grid(axis='x', color='#eeeeee')
        ax.set_axisbelow(True)
        ax.axhline(5.5, c='#cccccc', lw=.7)
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.59, .10), ncol=3, frameon=False)
    fig.text(.02, .035, 'CPU pilot: 100 updates per fit; mean ± sample SD across 3 paired data/training replicates.\n'
             'AP uses 50% anomaly prevalence. * Privileged true relationships. Construction FPR gate failed in one replicate.', fontsize=9)
    fig.subplots_adjust(left=.26, right=.98, bottom=.24, top=.91, wspace=.16)
    save(fig, out, 'primary_results')

    history = read_csv(evidence/'training_curves.csv')
    calibration = read_csv(evidence/'calibration_diagnostic.csv')
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.3), gridspec_kw={'width_ratios': [1.25, 1]})
    for i, arm in enumerate(CONFIG['arms']):
        epochs = np.arange(1, 11)
        values = np.array([[float(row['validation_mse']) for row in history
                            if row['arm'] == arm and int(row['epoch']) == epoch] for epoch in epochs])
        mean, sd = values.mean(1), values.std(1, ddof=1)
        axs[0].plot(epochs, mean, c=COLORS[i], ls=STYLES[i], lw=1.4, label=arm)
        if arm == 'frequency':
            axs[0].fill_between(epochs, mean-sd, mean+sd,
                                color=COLORS[i], alpha=.13)
    axs[0].set(xlabel='Epoch (10 updates each)', ylabel='Normal validation MSE', ylim=(0, 1.05),
                title='A  Training has not shown a plateau', xticks=[1, 5, 10])
    axs[0].legend(fontsize=8, ncol=2, frameon=False, loc='upper right')
    positions = np.arange(3)
    axs[1].scatter(positions, numbers(calibration, 'observed_clean_fpr')*100, c='#0072B2', s=38, marker='o', label='Observed clean FPR')
    axs[1].scatter(positions, numbers(calibration, 'ideal_distribution_fpr')*100, c='#333333', s=35, marker='x', label='Analytic normal-law FPR')
    for x, row in zip(positions, calibration):
        axs[1].annotate(f"{row['observed_clean_false_positives']}/256", (x, float(row['observed_clean_fpr'])*100),
                        xytext=(0, -17 if x == 2 else 8), textcoords='offset points', ha='center', fontsize=9)
    axs[1].axhline(5, color='#777777', ls=':', lw=1)
    axs[1].axhline(8, color='#D55E00', ls='--', lw=1)
    axs[1].text(-.3, 5, '5% nominal', ha='left', va='bottom', fontsize=8)
    axs[1].text(2.3, 8, '8% gate', ha='right', va='bottom', fontsize=8, color='#D55E00')
    axs[1].set(xlim=(-.4, 2.4), ylim=(0, 12.8), xticks=positions, xticklabels=[row['replicate'] for row in calibration],
                xlabel='Data / training replicate', ylabel='Known-relation false alarms (%)',
                title='B  The preset calibration gate failed')
    axs[1].legend(fontsize=8, frameon=False, loc='upper center')
    for ax in axs:
        ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True)
    fig.text(.02, .025, 'All 18 fits select epoch 10. Left: replicate means; shading is ±1 SD for per-patch masks only.\n'
             'Right: frozen q95 thresholds; benign controls have identical known-relation alarm counts. No threshold retuning.', fontsize=9)
    fig.subplots_adjust(left=.085, right=.98, top=.90, bottom=.23, wspace=.32)
    save(fig, out, 'limitations')

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 4.2))
    for ax, band in zip(axs, ['low', 'high']):
        corr = np.eye(8)
        for members in CONFIG[f'{band}_groups']:
            if len(members) > 1:
                i, j = members
                corr[i, j] = corr[j, i] = 1/(1+CONFIG['noise_sd']**2)
        ax.pcolormesh(np.arange(9)-.5, np.arange(9)-.5, corr, vmin=0, vmax=1, cmap='Blues', edgecolors='white', linewidth=.4)
        ax.set(aspect='equal', xticks=range(8), yticks=range(8), xlabel='Channel', ylabel='Channel',
               title=f'{band.title()}-band population correlation')
        ax.invert_yaxis()
        for i in range(8):
            for j in range(8):
                if i != j and corr[i, j] > 0:
                    ax.text(j, i, '.96', ha='center', va='center', color='white', fontsize=8)
    fig.text(.02, .025, 'The partner changes across bands; channels 6–7 are independent nuisance channels.\n'
             'Diagonal = 1; unlabelled off-diagonal cells = 0; labelled edges = 0.96.\n'
             'A 90° rotation of one channel preserves its power but breaks its band-specific phase relation.\n'
             'These positive correlations do not cancel when pooled; this task does not require a band-specific mask.', fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.34, wspace=.30)
    save(fig, out, 'construction')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.evidence, args.out)
