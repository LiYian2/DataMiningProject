"""Frozen alarm vectors and label-free trailing attribution; labels only score it."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = 'results/relations/normal-data-2021'
LOO = 'results/evidence_paths/path-ridge-v1'
PILOT = 'results/next19/localization-pilot-v1'
STRESS = 'results/next19/localization-stress-v1'
REF = 'results/evidence_paths/reference-2021-v1'
CPU = 'results/triage/cpu-v2'
GPU = 'results/triage/catch-v1'
WIDTH, HISTORY, TRAILING = 2048, 132, 64
PERIODS = ('validation1', 'validation2', 'calibration1', 'calibration2', 'train3')
RAW = 'dataset/hai-23.05/hai-train4.csv'
RAW_SHA = '56658c83657d42a65db982b864362e0d0ffeb96d1f7b357d5e76e3a5c522d940'
CHECKPOINT_SHA = '95b1788749f0bedad60d0f4d97ad275a21d6917bc85a88a63ea16f054c2a8f7d'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(root, frozen, gpu=False):
    for group in ('source_sha256', 'input_sha256') + (('gpu_input_sha256',) if gpu else ()):
        for name, digest in frozen[group].items():
            assert sha(root / name) == digest, f'Frozen file changed: {name}'


def error2(error):
    # Preserve the original model's arithmetic before readout aggregation.
    return np.square(error.astype(np.float64).reshape(-1, 15))


def trailing_mean(values, width=TRAILING):
    values = np.asarray(values, dtype=np.float64)
    sums = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - width)
    return (sums[end] - sums[start]) / (end - start)[:, None]


def orders(values):
    return np.argsort(-trailing_mean(values), axis=1, kind='stable')


def event_metrics(alarm, contribution, a, b, support, baseline=None, ranking=None):
    """Ranking is computed for the complete stream before using event boundaries."""
    ranking = orders(contribution) if ranking is None else ranking
    local_alarm = alarm[a:b]
    indices = np.flatnonzero(local_alarm)
    first = a + int(indices[0]) if len(indices) else None
    truth = set(support)
    row = dict(detected=bool(len(indices)), duration=b-a,
               event_coverage=float(local_alarm.mean()),
               first_alarm_index=first,
               first_hit_offset=int(indices[0]) if len(indices) else None,
               first_top1=int(ranking[first, 0]) if first is not None else None,
               first_top3=json.dumps(ranking[first, :3].tolist()) if first is not None else None,
               eligible=bool(truth), support=json.dumps(sorted(truth)))
    if baseline is not None:
        clean = baseline[a:b]
        row.update(baseline_hit=bool(clean.any()), new_point_hit=bool((local_alarm & ~clean).any()),
                   baseline_coverage=float(clean.mean()), new_coverage=float((local_alarm & ~clean).mean()))
    if truth:
        oracle = np.argsort(-contribution[a:b].mean(0), kind='stable')
        for k in (1, 2, 3, 5):
            correct = np.isin(ranking[a:b, :k], list(truth)).any(1)
            all_correct = np.isin(ranking[a:b, :k], list(truth)).sum(1) == len(truth)
            first_correct = bool(set(ranking[first, :k]) & truth) if first is not None else False
            first_all = truth <= set(ranking[first, :k]) if first is not None else False
            row.update({f'joint_first{k}': first_correct, f'joint_first_all{k}': bool(first_all),
                        f'joint_coverage{k}': float((local_alarm & correct).mean()),
                        f'joint_all_coverage{k}': float((local_alarm & all_correct).mean()),
                        f'oracle_joint{k}': bool(len(indices) and truth & set(oracle[:k])),
                        f'oracle_joint_all{k}': bool(len(indices) and truth <= set(oracle[:k]))})
    return row


def burden(alarm, normal=None):
    normal = np.ones(len(alarm), dtype=bool) if normal is None else normal
    assert normal.dtype == bool and alarm.dtype == bool and len(normal) == len(alarm)
    hours = int(normal.sum()) / 3600
    assert hours > 0
    edges = np.flatnonzero(np.diff(np.r_[False, normal, False].astype(int)))
    contiguous = merged = 0
    for a, b in edges.reshape(-1, 2):
        hits = np.flatnonzero(alarm[a:b])
        if len(hits):
            contiguous += 1 + int((np.diff(hits) > 1).sum())
            merged += 1 + int((np.diff(hits) > 61).sum())
    return dict(points=int(normal.sum()), normal_hours=hours,
                normal_fpr=float(alarm[normal].mean()), alarm_episodes=contiguous,
                alarm_episodes_per_hour=contiguous/hours, merged_episodes=merged,
                merged_episodes_per_hour=merged/hours, top3_inspections_per_hour=3*merged/hours)


def summarize(frame, keys):
    metrics = ['detected', 'event_coverage', 'baseline_coverage', 'new_coverage']
    metrics += [f'{prefix}{k}' for prefix in ('joint_first', 'joint_first_all', 'joint_coverage',
                                             'joint_all_coverage', 'oracle_joint', 'oracle_joint_all')
                for k in (1, 2, 3, 5)]
    values = {name: (name, 'mean') for name in metrics if name in frame}
    return frame.groupby(keys, dropna=False).agg(cases=('eligible', 'size'), **values).reset_index()


def calibration_rms(root, base):
    blocks = [error2(np.load(root / base / f'calibration{r}_residuals.npy')) for r in (1, 2)]
    result = np.concatenate(blocks).astype(np.float64).mean(0)
    assert np.isfinite(result).all() and (result > 0).all()
    return result


def loo_readouts(error, geometry, cal_rms):
    raw = error2(error)
    return dict(raw=raw, fit_rms=raw/geometry['fit_rms2'], calibration_rms=raw/cal_rms,
                glrt=np.square(error @ geometry['G_inverse_H_transpose']) / geometry['signature_denominator'])


def input_paths():
    paths = [RAW, f'{DATA}/columns.json', f'{DATA}/scaler.pkl', f'{DATA}/manifest.json',
             f'{DATA}/train1_real.npy', f'{DATA}/train2_real.npy', f'{DATA}/train3_real.npy', f'{PILOT}/geometry.npz',
             f'{PILOT}/manifest.json', f'{LOO}/model.npz', f'{LOO}/thresholds.json',
             f'{STRESS}/case_specs.json', f'{STRESS}/case_residuals.npy',
             f'{STRESS}/case_curves.npz', f'{STRESS}/case_rankings.csv',
             'results/context/attack-eligibility/event_eligibility.csv']
    for period in PERIODS:
        paths += [f'{LOO}/{period}_{name}.npy' for name in ('residuals', 'scores')]
    for record in (1, 2):
        paths += [f'results/evidence_paths/ridge-attacks-v1/test{record}_labels.npy']
        paths += [f'results/evidence_paths/ridge-attacks-v1/loo29-ridge_test{record}_{name}.npy'
                  for name in ('residuals', 'scores')]
    for seed in (2021, 3021, 4021):
        base = f'results/evidence_paths/reference-{seed}-v1'
        paths += [f'{base}/thresholds.json', f'{base}/manifest.json']
        for period in PERIODS:
            paths += [f'{base}/{period}_residuals.npy', f'{base}/{period}_time_scores.npy']
        for record in (1, 2):
            prefix = f'results/evidence_paths/reference-attacks-v1/reference-{seed}'
            paths += [f'{prefix}_test{record}_residuals.npy', f'{prefix}-time_test{record}_scores.npy']
    return sorted(paths)
