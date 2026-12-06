"""Render the complete small command-target summary; no model or raw data."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'evidence/graph-response-audit-v1/by_command_target.csv'
CERTIFICATE = HERE / 'evidence/graph-stage-a-v1/graph_certificate.json'
OUT = HERE / 'figures'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with SOURCE.open() as handle:
        rows = list(csv.DictReader(handle))
    certificate = json.loads(CERTIFICATE.read_text())
    commands = sorted(certificate['protected'])
    groups = [('TC', [j for j in certificate['groups']['TC'] if j < 15]),
              ('LC / FC', [j for j in certificate['groups']['LC_FC'] if j < 15]),
              ('Other known (PC / CC)', [j for g in ['PC', 'CC']
                                        for j in certificate['groups'][g] if j < 15]),
              ('Unknown mapping', [j for j in certificate['unknown_original_indices'] if j < 15])]
    order = [j for _, indices in groups for j in indices]
    assert sorted(order) == list(range(15)) and len(rows) == 60
    lookup = {(r['command'], int(r['target_index'])): r for r in rows}
    assert len(lookup) == 60 and all(int(r['target_cases']) == 64 for r in rows)
    matrix = np.array([[100 * float(lookup[c, j]['mean_ratio']) for j in order] for c in commands])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(14, 5.3))
    fig.subplots_adjust(left=.13, right=.88, top=.70, bottom=.26)
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=float(matrix.max()), aspect='auto')
    ax.set_xticks(range(15), [certificate['names'][j].removeprefix('P1_') for j in order], rotation=45, ha='right')
    ax.set_yticks(range(4), [c.removeprefix('P1_') for c in commands])
    ax.set_ylabel('Perturbed command')
    cursor = 0
    for label, indices in groups:
        center = cursor + (len(indices) - 1) / 2
        ax.text(center, -.75, label, ha='center', va='bottom', fontsize=10, weight='bold')
        if cursor:
            ax.axvline(cursor - .5, color='white', linewidth=3)
        cursor += len(indices)
    for i in range(4):
        for j in range(15):
            label = '<0.01' if matrix[i, j] < .005 else f'{matrix[i, j]:.2f}'
            ax.text(j, i, label, ha='center', va='center', fontsize=9,
                    color='white' if matrix[i, j] > .55 * matrix.max() else '#14283b')
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes([.90, .27, .014, .42])
    fig.colorbar(im, cax=cax, label='Mean response (% of target calibration RMSE)')
    fig.text(.13, .94, 'Fixed CATCH: command effects are weak and heterogeneous',
             fontsize=17, weight='bold', ha='left')
    fig.text(.13, .88, 'HAI normal windows · all 15 targets retained · 64 cases per command–target cell',
             fontsize=11, color='#425467')
    fig.text(.13, .83, 'Single-command telemetry offset: ±3 original fit SD during the central 512 of 2,048 points',
             fontsize=10, color='#425467')
    fig.text(.13, .10, 'Response = RMS over 2,048 points of changed − clean prediction, divided by frozen target calibration RMSE.', fontsize=10)
    fig.text(.13, .055, 'One checkpoint; two periods and two inference streams. Digital telemetry perturbations do not establish physical causality.', fontsize=10)
    OUT.mkdir(exist_ok=True)
    files = []
    for ext in ['png', 'svg', 'pdf']:
        path = OUT / f'graph_response.{ext}'
        fig.savefig(path, dpi=180, facecolor='white')
        files.append(path)
    plt.close(fig)
    (OUT / 'graph_response_provenance.json').write_text(json.dumps({
        'source_sha256': sha(Path(__file__)),
        'input_sha256': {str(p.relative_to(HERE)): sha(p) for p in [SOURCE, CERTIFICATE]},
        'output_sha256': {p.name: sha(p) for p in files},
        'scope': 'Descriptive plot from 60 complete small summary rows; no raw arrays or model runs.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
