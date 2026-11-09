"""Vector figures from confirmation tables; no data generation or fitting."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def save(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=180, facecolor='white')
    fig.savefig(out/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def plot(evidence, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    summary = {(r['condition'], r['method'], r['family']): r for r in rows(evidence/'summary.csv')}
    methods = ['channel_power', 'pooled_ridge', 'band_ridge', 'known_relation']
    labels = ['Marginal power', 'Pooled ridge', 'Separate-band ridge', 'Known relation*']
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 4.2), sharey=True)
    y = np.arange(4)
    for condition, offset, color, marker, label in [('stationary', -.12, '#0072B2', 'o', 'Same signs (+ / +)'),
                                                   ('opposing', .12, '#D55E00', 's', 'Opposing signs (+ / −)')]:
        matched = [summary[(condition, method, 'relation_flip')] for method in methods]
        for ax, metric in zip(axs, ['ap', 'alarm_fraction']):
            ax.errorbar([float(r[metric+'_mean']) for r in matched], y+offset,
                        xerr=[float(r[metric+'_sd']) for r in matched], fmt=marker,
                        color=color, ms=5, capsize=3, lw=1.2, label=label)
    axs[0].set_yticks(y, labels); axs[0].invert_yaxis()
    axs[0].axvline(.5, color='#999999', ls=':', lw=1)
    axs[0].set(xlabel='Average precision (AP)', title='A  Only pooled ridge loses separation')
    axs[1].set(xlabel='Recall at frozen normal q95', title='B  Band conditioning retains detection')
    for ax in axs:
        ax.set_xlim(-.03, 1.05); ax.set_xticks([0, .25, .5, .75, 1])
        ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
    handles, names = axs[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.60, .12), ncol=2, frameon=False)
    fig.text(.02, .025, 'Fresh synthetic confirmation: 3 paired data/fit replicates; mean ± sample SD; AP uses 50% anomaly prevalence.\n'
             '* Privileged true signed relation. Per cell: 4,096 clean records and their paired whole-channel sign flips. No CATCH training.', fontsize=9)
    fig.subplots_adjust(left=.23, right=.98, top=.89, bottom=.29, wspace=.20)
    save(fig, out, 'confirmation_results')

    coefficients = rows(evidence/'coefficients.csv')
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.8), sharey=True)
    for ax, condition, title in zip(axs, ['stationary', 'opposing'], ['Same normal signs (+ / +)', 'Opposing normal signs (+ / −)']):
        specifications = [('pooled_ridge', '0', 'Pooled'), ('band_ridge', '0', 'Low band'), ('band_ridge', '1', 'High band')]
        for pos, (method, part, name) in enumerate(specifications):
            selected = [r for r in coefficients if r['condition'] == condition and r['method'] == method and r['part'] == part and r['target'] == '1' and r['predictor'] == '0']
            actual = np.array([float(r['real']) for r in selected])
            population = float(selected[0]['population_real'])
            ax.errorbar(actual.mean(), pos-.07, xerr=actual.std(ddof=1), fmt='o', color='#0072B2', ms=5, capsize=3, label='Fitted mean ± SD' if pos == 0 else None)
            ax.scatter(population, pos+.07, marker='x', color='#333333', s=35, label='Population coefficient' if pos == 0 else None)
        ax.set(xlabel='Real coefficient: channel 0 → channel 1', title=title, xlim=(-1.12, 1.12), xticks=[-1, -.5, 0, .5, 1])
        ax.axvline(0, color='#999999', ls=':', lw=1)
        ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
    axs[0].set_yticks(range(3), ['Pooled', 'Low band', 'High band']); axs[0].invert_yaxis()
    handles, names = axs[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.53, .14), ncol=2, frameon=False)
    fig.text(.02, .025, 'The pooled coefficient cancels when normal signs oppose; separate bands retain opposite coefficients.\n'
             'Confirmation fits use only 1,024 normal records per cell. Population values include the fixed ridge penalty 0.01.', fontsize=9)
    fig.subplots_adjust(left=.12, right=.98, top=.87, bottom=.32, wspace=.18)
    save(fig, out, 'coefficient_cancellation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plot(args.evidence, args.out)
