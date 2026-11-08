"""Recompute the frozen audit on CPU from 29 hash-checked saved input files."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import event_result, normal_burden

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def paths(method):
    base = {'offline2048': 'results/evidence_paths/reference-2021-v1',
            'stream128': 'results/triage/stream128-v1',
            'loo': 'results/evidence_paths/path-ridge-v1'}[method]
    suffix = 'time_scores' if method == 'offline2048' else 'scores'
    result = {p: f'{base}/{p}_{suffix}.npy' for p in
              ('calibration1', 'calibration2', 'validation1', 'validation2', 'train3')}
    result['threshold'] = base + ('/threshold.json' if method == 'stream128' else '/thresholds.json')
    result['train4'] = {'offline2048': 'results/triage/catch-v1/train4_scores.npy',
                        'stream128': base+'/train4_scores.npy',
                        'loo': 'results/triage/cpu-v2/train4_loo_scores.npy'}[method]
    for r in (1, 2):
        result[f'test{r}'] = (f'results/evidence_paths/reference-attacks-v1/reference-2021-time_test{r}_scores.npy'
                             if method == 'offline2048' else
                             f'results/evidence_paths/ridge-attacks-v1/loo29-ridge_test{r}_scores.npy'
                             if method == 'loo' else f'{base}/test{r}_scores.npy')
    return result


def average_precision(y, score):
    """Independent non-interpolated AP: accumulate complete equal-score groups."""
    order = np.argsort(-score, kind='stable')
    y, score = y[order], score[order]
    ends = np.r_[np.flatnonzero(np.diff(score)), len(score)-1]
    tp = np.cumsum(y)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp/(ends+1)) / y.sum())


def execute(root, out):
    began = time.perf_counter()
    protocol = read(HERE/'protocol.json')
    frozen = read(HERE/'FREEZE.json')
    checks = []
    for name, digest in frozen['source_sha256'].items():
        assert sha(REPO/name) == digest, f'Source changed: {name}'
    for name, digest in read(HERE/'INPUTS.json').items():
        assert sha(root/name) == digest, f'Missing or changed saved input: {name}'
        checks.append('input/'+name)
    arrays, thresholds, cal_rows = {}, [], []
    # Freeze every threshold before opening either attack label file.
    for method in protocol['methods']:
        mapping = paths(method)
        arrays[method] = {}
        for period, n in {**protocol['normal_periods'], **{f'test{k}': v for k, v in protocol['test_lengths'].items()}}.items():
            x = np.load(root/mapping[period], allow_pickle=False).reshape(-1)
            offset = protocol['warmup'] if method == 'stream128' and period not in ('calibration1', 'calibration2', 'validation1', 'validation2') else 0
            assert len(x) == n-offset and np.isfinite(x).all(), (method, period, x.shape)
            # NaNs in unavailable prefix force accidental use to fail visibly.
            arrays[method][period] = np.r_[np.full(offset, np.nan), x]
        cal = np.r_[arrays[method]['calibration1'], arrays[method]['calibration2']]
        original = read(root/mapping['threshold'])['time']
        for alpha in protocol['calibration_alphas']:
            value = float(np.quantile(cal, 1-alpha, method=protocol['quantile_method']))
            if alpha == protocol['primary_alpha']:
                assert np.isclose(value, original, rtol=0, atol=5e-16), (method, value, original)
                value = original  # Retain the exact original operating point.
                checks.append('q99_original/'+method)
            thresholds.append(dict(method=method, alpha=alpha, threshold=value,
                                   calibration_points=len(cal), realized_calibration_fpr=float((cal>value).mean())))
    threshold_frame = pd.DataFrame(thresholds)
    threshold_frame.to_csv(out/'thresholds.csv', index=False)
    write(out/'threshold_freeze.json', dict(labels_read=False, sha256=sha(out/'thresholds.csv'),
                                           rule=protocol['calibration']))

    eligibility = pd.read_csv(REPO/'experiments/reproduce/attack_assets/event_eligibility.csv')
    assert len(eligibility) == protocol['expected_events'] and eligibility.direct_eligible.sum() == 13
    labels = {}
    for r in (1, 2):
        labels[r] = np.load(root/f'results/evidence_paths/ridge-attacks-v1/test{r}_labels.npy', allow_pickle=False).astype(bool)
        reconstructed = np.zeros(protocol['test_lengths'][str(r)], dtype=bool)
        for e in eligibility[eligibility.record == r].itertuples(index=False):
            assert not reconstructed[e.start_index:e.end_exclusive].any()
            reconstructed[e.start_index:e.end_exclusive] = True
        assert np.array_equal(labels[r], reconstructed)
        checks.append(f'exact_event_labels/{r}')

    events, normals, points = [], [], []
    warmup = protocol['warmup']
    for threshold in thresholds:
        method, alpha, limit = threshold['method'], threshold['alpha'], threshold['threshold']
        cadence = protocol['methods'][method]
        for period in protocol['normal_periods']:
            start = warmup if period in ('train3', 'train4') else 0
            normals.append(dict(method=method, alpha=alpha, period=period,
                                **normal_burden(arrays[method][period], limit, start, cadence)))
        for r in (1, 2):
            x, y = arrays[method][f'test{r}'], labels[r]
            mask = x[warmup:] > limit
            truth = y[warmup:]
            tp = int((mask & truth).sum()); fp = int((mask & ~truth).sum()); fn = int((~mask & truth).sum())
            points.append(dict(method=method, alpha=alpha, record=r, points=len(mask),
                               ap=average_precision(truth, x[warmup:]),
                               f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                               point_fpr=float(mask[~truth].mean())))
            shifts = protocol['test2_shift_seconds'] if r == 2 and alpha == protocol['primary_alpha'] else [0]
            for shift in shifts:
                for event in eligibility[eligibility.record == r].itertuples(index=False):
                    a, b = int(event.start_index)+shift, int(event.end_exclusive)+shift
                    row = event_result(x, limit, a, b, warmup, cadence)
                    assert row['timely'] <= row['clock_possible']
                    events.append(dict(method=method, alpha=alpha, record=r, attack_id=event.attack_id,
                                       shift_seconds=shift, start=a, end=b, **row))
    event_frame, normal_frame = pd.DataFrame(events), pd.DataFrame(normals)
    point_frame = pd.DataFrame(points)
    main = event_frame[event_frame.shift_seconds == 0]
    grouped = main.groupby(['method', 'alpha'], sort=True)
    summary = grouped.agg(events=('detected', 'size'), detected=('detected', 'sum'), timely=('timely', 'sum'),
                          clock_possible=('clock_possible', 'sum'), macro_coverage=('event_coverage', 'mean')).reset_index()
    assert summary.events.eq(52).all()
    summary['clock_blocked'] = summary.events-summary.clock_possible
    summary['score_limited_with_clock'] = summary.clock_possible-summary.timely
    deadline_rows = []
    for (method, alpha), part in grouped:
        for deadline in protocol['deadlines_seconds']:
            actual = int((part.timely & part.report_delay.le(deadline)).sum())
            ceiling = int((part.clock_possible & part.clock_delay.le(deadline)).sum())
            assert actual <= ceiling <= len(part)
            deadline_rows.append(dict(method=method, alpha=alpha, deadline_seconds=deadline,
                                      events=len(part), available_events=actual, clock_ceiling=ceiling))
    scenario_rows = []
    primary = event_frame[event_frame.alpha == protocol['primary_alpha']]
    for method in protocol['methods']:
        part = primary[primary.method == method]
        for shift in protocol['test2_shift_seconds']:
            selected = part[(part.record == 1) | ((part.record == 2) & (part.shift_seconds == shift))]
            assert len(selected) == 52
            scenario_rows.append(dict(method=method, test2_shift_seconds=shift, events=len(selected),
                                      detected=int(selected.detected.sum()), timely=int(selected.timely.sum()),
                                      clock_possible=int(selected.clock_possible.sum())))

    # Independent implementation must reproduce every old q99 primary result.
    historical = REPO/'experiments/triage/evidence/stream128-v1'
    old_detection = pd.read_csv(historical/'detection.csv')
    for row in old_detection[old_detection.arm == 'raw'].itertuples(index=False):
        new = summary[(summary.method == row.model) & (summary.alpha == protocol['primary_alpha'])].iloc[0]
        assert (int(new.events), int(new.detected), int(new.timely)) == (row.events, row.detected, row.available_before_end)
        assert np.isclose(new.macro_coverage, row.event_coverage, rtol=0, atol=1e-14)
        checks.append('historical_detection/'+row.model)
    for row in pd.read_csv(historical/'point_metrics.csv').itertuples(index=False):
        new = point_frame[(point_frame.method == row.model) & (point_frame.record == row.record) & (point_frame.alpha == .01)].iloc[0]
        for key, old_key in [('ap', 'ap'), ('f1', 'f1'), ('point_fpr', 'normal_fpr')]:
            assert np.isclose(new[key], getattr(row, old_key), rtol=0, atol=1e-14), (row.model, key)
            checks.append(f'historical_point/{row.model}/{row.record}/{key}')
    for row in pd.read_csv(historical/'normal_burden.csv').itertuples(index=False):
        new = normal_frame[(normal_frame.method == 'stream128') & (normal_frame.period == row.period) & (normal_frame.alpha == .01)].iloc[0]
        assert int(new.points) == row.points
        assert np.isclose(new.point_fpr, row.normal_fpr, rtol=0, atol=1e-14)
        checks.append('historical_normal/'+row.period)
    checks += ['all52_denominators', 'all13_eligibility_preserved', 'timely_le_clock_ceiling', 'thresholds_frozen_before_labels']
    tables = {'events.csv': event_frame, 'normal_burden.csv': normal_frame, 'point_metrics.csv': point_frame,
              'summary.csv': summary, 'deadlines.csv': pd.DataFrame(deadline_rows),
              'timing_sensitivity.csv': pd.DataFrame(scenario_rows)}
    for name, frame in tables.items():
        frame.to_csv(out/name, index=False)
    write(out/'checks.json', checks)
    for name, digest in read(HERE/'INPUTS.json').items():
        assert sha(root/name) == digest
    write(out/'manifest.json', dict(status='COMPLETED', source_freeze_sha256=sha(HERE/'FREEZE.json'),
        source_commit=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        elapsed_seconds=time.perf_counter()-began, checks=len(checks), gpu_jobs=0, model_forwards=0,
        training_updates=0, new_holdout=False, original_thresholds_changed=False,
        diagnostic_thresholds=len(thresholds), input_files=29,
        output_sha256={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in ('.csv', '.json') and p.name != 'status.json'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=REPO)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'status.json', dict(status='RUNNING'))
    try:
        execute(args.input_root.resolve(), args.out.resolve())
    except Exception:
        write(args.out/'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise
    write(args.out/'status.json', dict(status='COMPLETED'))
    print('Completed:', args.out)
