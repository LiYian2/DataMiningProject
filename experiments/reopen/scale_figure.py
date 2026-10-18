"""Plot verified small summary tables; no model, raw data or threshold fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(normal_path, probe_path, out):
    normal = pd.read_csv(normal_path)
    probes = pd.read_csv(probe_path)
    arms = ['original', 'constant', 'rolled', 'real']
    labels = ['Original LOO', 'Constant scale', 'Rolled context', 'Real context']
    periods = ['validation1', 'validation2', 'train3']
    shapes = ['step8', 'step128', 'step512', 'ramp512', 'sine128']
    colors = ['#586574', '#C28323', '#8B6BAE', '#247C85']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={'width_ratios': [1, 1.3]})
    ax = axes[0]
    for j, (arm, label, color) in enumerate(zip(arms, labels, colors)):
        values = normal.set_index(['arm', 'period']).loc[[(arm, p) for p in periods], 'normal_fpr'].to_numpy() * 100
        bars = ax.bar(np.arange(3) + (j - 1.5) * .19, values, width=.18, label=label, color=color)
        if arm == 'real':
            ax.bar_label(bars, labels=[f'{v:.3f}' if v else '0' for v in values], padding=3, fontsize=8)
    ax.set(xticks=np.arange(3), xticklabels=['Validation 1', 'Validation 2', 'Normal train3'],
           ylabel='Normal false-positive rate (%)', ylim=(0, 2.2), title='A  Normal alarm burden')
    ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper center')
    table = probes[probes.family == 'coordinate'].set_index(['arm', 'pattern'])
    matrix = np.array([[table.loc[(a, s), 'new_coverage'] for s in shapes] for a in arms]) * 100
    assert np.isfinite(matrix).all() and np.all((matrix >= 0) & (matrix <= 100))
    assert all(table.loc[(a, s), 'cases'] == 120 for a in arms for s in shapes)
    ax = axes[1]
    ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f'{matrix[i, j]:.1f}%', ha='center', va='center',
                    color='white' if matrix[i, j] > 58 else '#182B3A')
    ax.set(xticks=np.arange(5), xticklabels=['Step 8', 'Step 128', 'Step 512', 'Ramp 512', 'Sine 128'],
           yticks=np.arange(4), yticklabels=labels, title='B  Added coverage over the full injected interval')
    ax.tick_params(length=0)
    fig.text(.5, .025, 'Fixed heads and normal-only thresholds. Each shape: 120 coordinate cases, including misses. Synthetic probes; no attack labels.',
             ha='center', fontsize=8, color='#4B5563')
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=2)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'conditional_scale.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    inputs = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [normal_path, probe_path]}
    (out / 'provenance.json').write_text(json.dumps({'inputs_sha256': inputs,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Small verified tables only; no model evaluation or parameter selection.'}, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--normal', type=Path, required=True)
    p.add_argument('--probes', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    main(a.normal, a.probes, a.out)
