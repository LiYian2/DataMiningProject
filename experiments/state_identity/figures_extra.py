"""Show all transfer-period false alarms and the exploratory use audit."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/state_identity'
OUT = BASE / 'summary-v1/figures-extra'
OUT.mkdir(exist_ok=False)
models = ['00', '10', '01', '11', 'historical-hidden-fixed', 'loo29']
labels = ['Shared token', '+ Identity', '+ State', '+ Both', 'Old hidden/fixed', 'LOO29 Ridge']
periods = ['validation1', 'validation2', 'train3']
normal = pd.read_csv(BASE / 'summary-v1/normal_all.csv', dtype={'model': str})
values = 100 * normal.pivot(index='period', columns='model', values='normal_fpr').loc[periods, models].to_numpy()
fig, ax = plt.subplots(figsize=(9, 3.6), layout='constrained')
im = ax.imshow(values, cmap='RdYlGn_r', vmin=0, vmax=4, aspect='auto')
for i in range(3):
    for j in range(6):
        ax.text(j, i, f'{values[i,j]:.2f}%', ha='center', va='center', fontsize=12,
                color='white' if values[i,j] > 3 else 'black')
ax.set_xticks(range(6), labels, rotation=20, ha='right')
ax.set_yticks(range(3), periods)
ax.set_title('Normal false alarms: the frozen gate requires every period to be at most 2%')
fig.colorbar(im, ax=ax, label='False-positive points (%)')
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'all-transfer-false-alarms.{ext}', dpi=180, bbox_inches='tight')
plt.close(fig)

changes = pd.read_csv(BASE / 'use-audit-v1/prediction_changes.csv', dtype={'arm': str})
keys = [('10', 'identity'), ('01', 'state'), ('11', 'identity'), ('11', 'state')]
rms = [np.sqrt(np.square(changes.loc[(changes.arm == arm) & (changes.disabled_factor == factor),
                                     'prediction_change_rmse']).mean()) for arm, factor in keys]
fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
ax.bar(range(4), rms, color=['#3b82f6', '#e69f00', '#3b82f6', '#e69f00'])
ax.set_xticks(range(4), ['ID-only: remove ID', 'State-only: remove state',
                        'Both: remove ID', 'Both: remove state'], rotation=15, ha='right')
ax.set_ylabel('Prediction-change RMS (standardized units)')
ax.set_title('Trained models use both interfaces\nFour fixed clean windows; input removal changes distribution')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=.15)
ax.set_axisbelow(True)
for i, value in enumerate(rms):
    ax.text(i, value+.01, f'{value:.3f}', ha='center')
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'fixed-weight-interface-use.{ext}', dpi=180, bbox_inches='tight')
