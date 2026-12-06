"""Verify saved frozen scores and render a descriptive HAI evidence summary.

No fitting, threshold selection, uncertainty from pseudo-independent time points,
or test2-guided detector changes. Run this small postprocessing job through Slurm.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/swat'))
from run import metrics, write_json
from diagnose_expanded import coverage

OUT = ROOT / 'results/hai/final-report-2021'
SOURCES = {
    'test1 development': ROOT / 'results/hai/expanded-2021',
    'test2 confirmation': ROOT / 'results/hai/test2-confirmation-v2-2021',
}
MODELS = ['pca', 'iforest', 'catch-score']
NAMES = ['PCA', 'Isolation Forest', 'CATCH']


def read_json(path):
    return json.loads(path.read_text())


def main():
    OUT.mkdir(exist_ok=False)
    rows, event_rows, checks = [], [], []
    for record, folder in SOURCES.items():
        assert read_json(folder / 'status.json')['status'] == 'COMPLETED'
        labels = np.load(folder / 'labels.npy')
        for name in MODELS:
            saved = read_json(folder / name / 'metrics.json')
            source = read_json(SOURCES['test1 development'] / name / 'metrics.json')
            assert saved['threshold'] == source['threshold']
            scores = np.load(folder / name / 'test_scores.npy')[:len(labels)]
            assert len(scores) == len(labels) and np.isfinite(scores).all()
            predictions = scores > saved['threshold']
            computed = metrics(labels, scores, predictions)
            differences = {key: abs(value - saved[key]) for key, value in computed.items() if value is not None}
            assert max(differences.values()) < 1e-12
            events = coverage(labels, predictions, name)
            for event in events:
                event['record'] = record
            event_rows.extend(events)
            computed.update(record=record, model=name, threshold=saved['threshold'],
                            prevalence=float(labels.mean()),
                            event_mean_coverage=float(np.mean([event['coverage'] for event in events])),
                            event_median_coverage=float(np.median([event['coverage'] for event in events])),
                            event_central_half_mean=float(np.mean([event['central_half_coverage'] for event in events])))
            rows.append(computed)
            checks.append({'record': record, 'model': name,
                           'maximum_metric_recompute_difference': max(differences.values()),
                           'threshold_exactly_equal_to_expanded_source': True,
                           'score_sha256': hashlib.sha256(scores.tobytes()).hexdigest()})
    frame = pd.DataFrame(rows)
    events = pd.DataFrame(event_rows)
    frame.to_csv(OUT / 'comparison.csv', index=False)
    events.to_csv(OUT / 'events_corrected.csv', index=False)
    write_json(OUT / 'verification.json', {
        'job_id': os.environ.get('SLURM_JOB_ID'), 'checks': checks,
        'scope': 'Saved-score metric recomputation and frozen-threshold equality; no model updates.',
        'test2_alignment': read_json(SOURCES['test2 confirmation'] / 'alignment.json'),
        'test2_provenance': read_json(SOURCES['test2 confirmation'] / 'provenance.json'),
    })

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3))
    specs = [('average_precision', 'Average precision', 1, .8),
             ('f1', 'F1 at the frozen normal threshold', 1, .8),
             ('normal_point_fpr', 'Normal false-positive rate (%)', 100, 4.5),
             ('event_median_coverage', 'Median within-event coverage (%)', 100, 55)]
    positions = np.arange(3)
    colors = ['#5476a8', '#de8f46']
    for ax, (key, title, multiplier, upper) in zip(axes.flat, specs):
        for i, record in enumerate(SOURCES):
            subset = frame[frame.record == record].set_index('model').loc[MODELS]
            values = subset[key].to_numpy() * multiplier
            bars = ax.bar(positions + (i - .5) * .34, values, width=.32,
                          color=colors[i], label=record, zorder=3)
            ax.bar_label(bars, labels=[f'{value:.3f}' if multiplier == 1 else f'{value:.2f}' for value in values],
                         padding=3, fontsize=9)
        ax.set_title(title, fontsize=12, loc='left', pad=13)
        ax.set_xticks(positions, NAMES)
        ax.set_ylim(0, upper)
        ax.grid(axis='y', alpha=.2, zorder=0)
    fig.suptitle('Frozen HAI models: development vs held-out recording', fontsize=15, y=.995)
    handles, legends = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legends, loc='upper center', bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
    fig.text(.06, .016, 'Same checkpoints and thresholds; seed 2021. Test2 uses original label row order, verified at minute precision.\n'
             'No point adjustment. Each recording is one correlated sequence; no three-seed generalization claim.', fontsize=9, color='#444444')
    fig.tight_layout(rect=(0, .065, 1, .9), h_pad=2)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'hai_recording_comparison.{extension}', dpi=180)
    plt.close(fig)

    subset = events[events.record == 'test2 confirmation']
    matrix = subset.pivot(index='model', columns='label_run_id', values='coverage').loc[MODELS]
    fig, ax = plt.subplots(figsize=(12, 3))
    im = ax.imshow(matrix.to_numpy() * 100, vmin=0, vmax=100, cmap='viridis', aspect='auto', interpolation='nearest')
    ax.set_yticks(np.arange(3), NAMES)
    ax.set_xticks(np.arange(len(matrix.columns)), matrix.columns, fontsize=8)
    ax.set_xlabel('Contiguous label run in chronological order (not verified attack IDs)')
    ax.set_title('Test2: fraction of each event detected at the frozen threshold', loc='left', pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(im, ax=ax, pad=.018, fraction=.035)
    colorbar.set_label('Coverage (%)')
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'test2_event_coverage.{extension}', dpi=180)
    plt.close(fig)
    (OUT / Path(__file__).name).write_text(Path(__file__).read_text())
    write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    print(frame.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
