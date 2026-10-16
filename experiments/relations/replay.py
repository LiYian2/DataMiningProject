"""Offline case replay from the evidence bundle; no GPU, model fitting or raw CSVs.

Example:
  python replay.py --bundle /path/to/relations-extension --record 2 \
      --model catch-real-time --case missed --output /tmp/catch-missed
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_case(bundle, record, model):
    root = bundle / 'results/relations'
    targets = json.loads((root / 'normal-data-2021/columns.json').read_text())['targets']
    if record in (1, 2):
        folder = root / 'attack-evaluation-2021'
        scores_path = folder / f'{model}_test{record}_scores.npy'
        score = np.load(scores_path)
        threshold = json.loads((folder / 'source_freeze.json').read_text())['thresholds'][model]
        label_path = bundle / f'labels_test{record}.npy'
        labels = np.load(label_path).astype(bool)
        signal_path = root / f'attack-data-2021/test{record}_real.npy'
        events = pd.read_csv(folder / 'events_and_localization.csv', keep_default_na=False)
        events = events[(events.model == model) & (events.record == record)]
        base = model.rsplit('-', 1)[0] if model != 'if' else None
        residual_path = folder / f'{base}_test{record}_residuals.npy' if base else None
    else:
        assert record == 3
        events = pd.DataFrame()
        signal_path = root / 'normal-data-2021/train3_real.npy'
        if model.startswith('catch-'):
            _, mode, form = model.split('-')
            folder = root / f'catch-context-2021/{mode}'
            scores_path = folder / f'train3_{form}_scores.npy'
            residual_path = folder / 'train3_residuals.npy'
            threshold = json.loads((folder / 'thresholds.json').read_text())[form]
        elif model.startswith('pca-') or model == 'if':
            folder = root / 'baselines-2021'
            scores_path = folder / f'{model}_train3_scores.npy'
            residual_path = folder / 'pca_train3_residuals.npy' if model.startswith('pca-') else None
            threshold = json.loads((folder / 'thresholds.json').read_text())[model]
        else:
            base, form = model.rsplit('-', 1)
            assert base in ('gdn', 'persistence')
            folder = root / f'gdn-2021/{base}'
            scores_path = folder / f'train3_{form}_scores.npy'
            residual_path = folder / 'train3_residuals.npy'
            threshold = json.loads((folder / 'thresholds.json').read_text())[form]
        score = np.load(scores_path)
        if model.startswith(('gdn-', 'persistence-')):
            score = np.r_[np.full(5, np.nan), score]
        labels = np.zeros(len(score), dtype=bool)
        label_path = None
    signals = np.load(signal_path, mmap_mode='r')[:len(score), :15]
    error = np.load(residual_path, mmap_mode='r').reshape(-1, 15) if residual_path else None
    if record == 3 and model.startswith(('gdn-', 'persistence-')):
        error = np.concatenate([np.full((5, 15), np.nan), error])
    assert len(signals) == len(score) == len(labels)
    return {'score': score, 'threshold': threshold, 'labels': labels, 'signals': signals,
            'error': error, 'targets': targets, 'events': events,
            'paths': [p for p in (scores_path, residual_path, signal_path, label_path) if p is not None]}


def select_span(data, kind, attack_id):
    score, label, events = data['score'], data['labels'], data['events']
    alarm = score > data['threshold']
    event = None
    if attack_id or kind in ('detected', 'missed'):
        if events.empty:
            raise ValueError('Attack cases require record1 or record2')
        if attack_id:
            selected = events[events.attack_id == attack_id]
            if len(selected) != 1:
                raise ValueError(f'Attack {attack_id} is not in this recording')
            event = selected.iloc[0]
        else:
            # Deterministic illustrative extrema, not a representative average.
            ascending = kind == 'missed'
            event = events.sort_values(['coverage', 'start'], ascending=[ascending, True]).iloc[0]
        a = max(8, int(event.start)-512)
        b = min(len(score), int(event.end_exclusive)+512)
        selection = f"{event.attack_id}: {'lowest' if kind == 'missed' else 'highest'} coverage case" if not attack_id else str(event.attack_id)
    elif kind == 'false-alarm':
        indices = np.flatnonzero((~label) & alarm & np.isfinite(score) & (np.arange(len(score)) >= 8))
        if not len(indices):
            raise ValueError('No false alarm exists for this model/record')
        first = int(indices[0])
        a, b = max(8, first-512), min(len(score), first+1536)
        selection = 'First normal-label alarm; neighboring attacks, if any, remain visible'
    else:
        clean = (~label) & (~alarm) & np.isfinite(score)
        clean[:8] = False
        counts = np.r_[0, np.cumsum(clean)]
        starts = np.flatnonzero(counts[2048:] - counts[:-2048] == 2048)
        if not len(starts):
            raise ValueError('No complete2048-point normal, non-alarm window exists')
        a, b = int(starts[0]), int(starts[0]+2048)
        selection = 'First2048-point normal-label window without alarms'
    return a, b, event, selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--record', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--model', default='catch-real-time')
    parser.add_argument('--case', choices=('normal', 'detected', 'missed', 'false-alarm'), default='detected')
    parser.add_argument('--attack-id')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = load_case(args.bundle, args.record, args.model)
    a, b, event, selection = select_span(data, args.case, args.attack_id)
    args.output.mkdir(parents=True, exist_ok=False)
    error = data['error']
    rank = np.argsort(-np.square(error[a:b].astype(np.float64)).mean(0), kind='stable') if error is not None else np.arange(15)
    replay_exact = None
    if args.model.endswith('-time'):
        reconstructed = np.square(error[a:b].astype(np.float64)).mean(1)
        assert np.array_equal(reconstructed, data['score'][a:b])
        replay_exact = True
    rows = 3 if error is not None else 2
    fig, axes = plt.subplots(rows, 1, figsize=(11, 3.1*rows), layout='constrained')
    t = np.arange(a, b)
    # Display downsampling only; selections, metrics and ranks use every point.
    step = max(1, int(np.ceil(len(t)/5000)))
    for j in rank[:3]:
        axes[0].plot(t[::step], data['signals'][a:b:step, j], linewidth=.9, label=data['targets'][j])
    axes[0].set_ylabel('Signal (normal-fit SD units)')
    axes[0].legend(loc='upper right', ncols=3, fontsize=8)
    axes[1].plot(t, data['score'][a:b], color='#255b8a', linewidth=.9)
    axes[1].axhline(data['threshold'], color='#bc4a30', linestyle='--', label='Frozen normal q99')
    axes[1].set_yscale('symlog', linthresh=max(abs(data['threshold'])*.1, 1e-6))
    axes[1].set_ylabel('Anomaly score (symlog)')
    axes[1].legend(fontsize=9)
    for axis in axes[:2]:
        edges = np.diff(np.r_[False, data['labels'][a:b], False].astype(int))
        for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            axis.axvspan(a+left, a+right, color='#efba63', alpha=.25)
        axis.set_xlabel('Recorded row index (feature cadence1s; shaded = labeled attack)')
        axis.grid(alpha=.18)
    if error is not None:
        channel_mse = np.square(error[a:b].astype(np.float64)).mean(0)
        axes[2].barh(np.arange(15), channel_mse[rank], color='#448b80')
        axes[2].set_yticks(np.arange(15), [data['targets'][j] for j in rank], fontsize=8)
        axes[2].invert_yaxis()
        axes[2].set_xlabel('Mean squared residual over displayed span; this panel always uses time residuals')
        axes[2].grid(axis='x', alpha=.18)
    fig.suptitle(f'{args.model} | record{args.record} | {selection}', fontsize=12)
    fig.savefig(args.output / 'case.png', dpi=160)
    fig.savefig(args.output / 'case.pdf')
    plt.close(fig)
    metadata = {'model': args.model, 'record': args.record, 'selection': selection,
                'span': [a, b], 'threshold': data['threshold'], 'time_score_replay_exact': replay_exact,
                'display_downsampling_step': step, 'all_metrics_use_full_resolution': True,
                'scope': 'offline fixed-score replay; exploratory attacks, no causal root-cause claim',
                'localization_note': 'Event ranks below use the model score form; figure bar uses displayed-span time MSE.',
                'source_sha256': {str(p.relative_to(args.bundle)): digest(p) for p in data['paths']}}
    if event is not None:
        metadata['event'] = json.loads(event.to_json())
    (args.output / 'case.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(args.output.resolve()), 'selection': selection, 'span': [a, b],
                      'time_score_replay_exact': replay_exact}, indent=2))


if __name__ == '__main__':
    main()
