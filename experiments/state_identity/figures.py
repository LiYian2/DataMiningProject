"""Export fixed summary plots; no fitting, threshold changes or model inference."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/state_identity/summary-v1'
OUT = SOURCE / 'figures'
MODELS = ['00', '10', '01', '11', 'historical-hidden-fixed', 'loo29']
LABELS = ['Shared token', '+ Identity', '+ State', '+ Both', 'Old hidden/fixed', 'LOO29 Ridge']
COLORS = ['#6b7280', '#3b82f6', '#e69f00', '#009e73', '#b6b6b6', '#cc79a7']


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    normal = pd.read_csv(SOURCE / 'normal_all.csv', dtype={'model': str})
    shape = pd.read_csv(SOURCE / 'synthetic_by_shape.csv', dtype={'model': str})
    shape = shape[shape.case_type == 'coordinate']
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for axis, metric, title in zip(axes[0], ['mse', 'normal_fpr'],
                                  ['Normal train3 prediction error', 'Normal train3 false alarms']):
        y = normal[normal.period == 'train3'].set_index('model').loc[MODELS, metric].to_numpy()
        factor = 100 if metric == 'normal_fpr' else 1
        axis.bar(x, factor*y, color=COLORS)
        axis.set_title(title)
        axis.set_ylabel('False-positive points (%)' if factor == 100 else 'Mean standardized squared error')
        if factor == 100:
            axis.axhline(2, color='black', linestyle='--', linewidth=1, label='Frozen 2% gate')
            axis.legend(frameon=False)
    for axis, metric, title in zip(axes[1], ['new_coverage', 'interior132_new_coverage'],
                                  ['Sustained perturbation new coverage', 'Coverage after the first 132 points']):
        for k, (pattern, hatch) in enumerate([('step512', ''), ('ramp512', '//')]):
            y = shape[shape.pattern == pattern].set_index('model').loc[MODELS, metric].to_numpy()
            axis.bar(x+(k-.5)*.36, 100*y, width=.36, color=COLORS, hatch=hatch,
                     edgecolor='white', label=pattern)
        axis.set_title(title)
        axis.set_ylabel('Newly alarming perturbed points (%)')
        axis.set_ylim(0, 105)
        axis.legend(frameon=False)
    for axis in axes.flat:
        axis.set_xticks(x, LABELS, rotation=25, ha='right')
        axis.grid(axis='y', alpha=.15)
        axis.set_axisbelow(True)
    fig.suptitle('Target-excluding CATCH: identity and visible operating state\n'
                 'One training seed; 120 coordinate cases per shape; references are external', fontsize=13)
    save(fig, 'normal-transfer-and-sustained-response')

    decomp = pd.read_csv(SOURCE / 'normal_pooled_decomposition.csv', dtype={'model': str})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained', sharey=True)
    for axis, period in zip(axes, ['validation1', 'validation2', 'train3']):
        data = decomp[decomp.period == period].set_index('model').loc[MODELS]
        axis.bar(x, data.dc_mse, label='Window-mean error (DC)', color='#e69f00')
        axis.bar(x, data.ac_mse, bottom=data.dc_mse, label='Centered error (AC)', color='#56b4e9')
        axis.set_title(period)
        axis.set_xticks(x, LABELS, rotation=35, ha='right')
        axis.grid(axis='y', alpha=.15)
    axes[0].set_ylabel('Mean standardized squared error')
    axes[-1].legend(frameon=False, fontsize=9)
    save(fig, 'normal-mean-and-shape-errors')

    history = pd.read_csv(SOURCE / 'learning_curves.csv', dtype={'model': str})
    fig, axis = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for model, label, color in zip(MODELS[:4], LABELS[:4], COLORS[:4]):
        values = history[history.model == model]
        axis.plot(values.epoch, values.validation_mse, '-o', color=color, label=label, markersize=3)
    axis.set(xlabel='Epoch (fixed budget: 12)', ylabel='Mean validation1/2 MSE',
             title='Checkpoint selection uses validation only')
    axis.legend(frameon=False)
    axis.grid(alpha=.15)
    save(fig, 'validation-learning-curves')


if __name__ == '__main__':
    main()
