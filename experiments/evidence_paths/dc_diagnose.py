"""Post-hoc normal-score diagnosis; no fitting, recalibration, or detector rescue.

DC and AC are defined on each complete 2048-point window BEFORE selecting alarm
points. Conditional energies retain the signed cross term, which need not vanish.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'results/evidence_paths/dc-readout-normal-v1'
OUT = ROOT / 'results/evidence_paths/dc-readout-diagnosis-v1'
LOO, HYBRID = 'loo29', 'catch-ac-loo-dc'
READOUTS = (LOO, HYBRID)
PERIODS = ('validation1', 'validation2', 'calibration1', 'calibration2', 'train3')
WIDTH, TARGETS = 2048, 15
COLUMNS = 'source/results/relations/normal-data-2021/columns.json'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def close_check(checks, name, actual, expected):
    """Same fixed algebraic tolerance as the original readout screen."""
    passed = bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-10))
    checks.append(dict(check=name, passed=passed,
        maximum_absolute_error=float(np.max(np.abs(actual - expected)))))
    assert passed, f'Algebraic check failed: {name}'


def freeze():
    manifest = json.loads((SOURCE / 'manifest.json').read_text())
    assert json.loads((SOURCE / 'status.json').read_text())['status'] == 'COMPLETED'
    assert manifest['normal_only'] and not manifest['attack_data_used'] and not manifest['train4_used']
    assert manifest['gate_passed'] is False
    names = ['manifest.json', 'status.json', 'gate.json', 'thresholds.json', 'source_freeze.json', COLUMNS]
    names += [f'{mode}_{period}_scores.npy' for period in PERIODS for mode in READOUTS]
    names += [f'{mode}_train3_residuals.npy' for mode in READOUTS]
    frozen = {name: sha(SOURCE / name) for name in names}
    for name in names:
        if name not in ('manifest.json', 'status.json', COLUMNS):
            assert frozen[name] == manifest['artifact_sha256'][name], f'Changed source artifact: {name}'
    source_freeze = json.loads((SOURCE / 'source_freeze.json').read_text())
    assert frozen['source_freeze.json'] == manifest['source_freeze_sha256']
    assert frozen[COLUMNS] == source_freeze['input_and_source_sha256']['results/relations/normal-data-2021/columns.json']
    gate = json.loads((SOURCE / 'gate.json').read_text())
    assert gate['passed'] is False and gate['decision'] == 'STOP_NORMAL_SCREEN_FAILED'
    assert not gate['attacks_evaluated'] and not gate['atlas_evaluated']
    thresholds = json.loads((SOURCE / 'thresholds.json').read_text())
    assert thresholds['score'] == 'mean15_squared_residual' and thresholds['quantile'] == 0.99
    assert thresholds['calibration_periods'] == ['calibration1', 'calibration2']
    assert thresholds['original_thresholds_exact']
    threshold = {mode: thresholds['values'][mode] for mode in READOUTS}
    assert all(np.isfinite(value) and value > 0 for value in threshold.values())
    columns = json.loads((SOURCE / COLUMNS).read_text())
    targets = columns['targets']
    assert len(targets) == len(set(targets)) == TARGETS and targets == columns['base'][:TARGETS]
    shutil.copyfile(Path(__file__), OUT / 'dc_diagnose.py')
    for name in ('gate.json', 'thresholds.json', 'manifest.json'):
        shutil.copyfile(SOURCE / name, OUT / f'input_{name}')
    shutil.copyfile(SOURCE / COLUMNS, OUT / 'input_columns.json')
    write(OUT / 'input_freeze.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source=str(SOURCE.relative_to(ROOT)), input_sha256=frozen,
        source_sha256=sha(Path(__file__)), original_candidate_decision=gate['decision']))
    return frozen, threshold, targets


def score_cross(threshold):
    cross, counts, train3 = [], [], None
    for period in PERIODS:
        scores = {mode: np.load(SOURCE / f'{mode}_{period}_scores.npy') for mode in READOUTS}
        points = 124928 if period == 'train3' else 32768
        assert all(s.shape == (points,) and s.dtype == np.float64 and np.isfinite(s).all()
                   for s in scores.values())
        for mode in READOUTS:
            for rule in READOUTS:
                alarms = scores[mode] > threshold[rule]
                cross.append(dict(period=period, score_source=mode, threshold_source=rule,
                    comparison='original' if mode == rule else 'descriptive_cross_only',
                    threshold=threshold[rule], points=points, mean_score=float(scores[mode].mean()),
                    alarm_points=int(alarms.sum()), diagnostic_fpr=float(alarms.mean())))
        alarm = {mode: scores[mode] > threshold[mode] for mode in READOUTS}
        masks = dict(loo_alarm=alarm[LOO], hybrid_alarm=alarm[HYBRID],
            both_alarm=alarm[LOO] & alarm[HYBRID],
            added_hybrid_alarm=alarm[HYBRID] & ~alarm[LOO],
            removed_loo_alarm=alarm[LOO] & ~alarm[HYBRID],
            neither_alarm=~alarm[LOO] & ~alarm[HYBRID])
        row = dict(period=period, points=points)
        for name, mask in masks.items():
            row[name + '_points'] = int(mask.sum())
            row[name + '_fraction_of_period'] = float(mask.mean())
        assert sum(row[name + '_points'] for name in
                   ('both_alarm', 'added_hybrid_alarm', 'removed_loo_alarm', 'neither_alarm')) == points
        counts.append(row)
        if period == 'train3':
            train3 = (scores, masks['added_hybrid_alarm'])
    pd.DataFrame(cross).to_csv(OUT / 'score_threshold_cross.csv', index=False)
    pd.DataFrame(counts).to_csv(OUT / 'alarm_sets.csv', index=False)
    return train3


def subset_components(error, window_dc, mask):
    """All sums are over selected time points; DC uses full-window means."""
    residual = error.reshape(-1, error.shape[-1])[mask]
    dc = np.broadcast_to(window_dc, error.shape).reshape(-1, error.shape[-1])[mask]
    ac = residual - dc
    return dict(total=np.square(residual).sum(0), dc=np.square(dc).sum(0),
        ac=np.square(ac).sum(0), cross=(2 * dc * ac).sum(0)), dict(
        residual=residual.sum(0), dc=dc.sum(0), ac=ac.sum(0))


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def decompose_train3(scores, added_mask, targets, checks):
    errors, dc_means = {}, {}
    for mode in READOUTS:
        error = np.load(SOURCE / f'{mode}_train3_residuals.npy')
        assert error.shape == (61, WIDTH, TARGETS) and error.dtype == np.float64 and np.isfinite(error).all()
        exact = bool(np.array_equal(np.square(error).mean(2).reshape(-1), scores[mode]))
        checks.append(dict(check=mode + '_saved_score_replay', passed=exact, exact=True))
        assert exact, f'{mode}: saved score replay failed'
        errors[mode], dc_means[mode] = error, error.mean(1, keepdims=True)
    close_check(checks, 'hybrid_full_window_dc_equals_loo', dc_means[HYBRID], dc_means[LOO])
    masks = dict(all=np.ones(len(added_mask), dtype=bool), added_hybrid_alarm=added_mask)
    channels, pooled = [], []
    for subset, mask in masks.items():
        points = int(mask.sum())
        common = dict(period='train3', subset=subset, subset_points=points,
            period_points=len(mask), subset_fraction_of_period=float(mask.mean()))
        for mode in READOUTS:
            energy, sums = subset_components(errors[mode], dc_means[mode], mask)
            # Check mean energies so the tolerance is independent of subset size.
            divisor = max(points, 1)
            close_check(checks, f'{mode}_{subset}_signed_energy_identity',
                energy['total'] / divisor, (energy['dc'] + energy['ac'] + energy['cross']) / divisor)
            if subset == 'all':
                close_check(checks, mode + '_complete_window_cross_mean_zero',
                    energy['cross'] / divisor, np.zeros(TARGETS))
            total_energy = float(energy['total'].sum())
            for j, target in enumerate(targets):
                row = dict(**common, readout=mode, target=target, all_target_energy_sum=total_energy,
                    target_energy_fraction=fraction(energy['total'][j], total_energy))
                for part in ('total', 'dc', 'ac', 'cross'):
                    # Cross shares are signed; no clipping/positive renormalization.
                    key = 'cross_signed' if part == 'cross' else part
                    row[key + '_energy'] = float(energy[part][j])
                    row[key + '_mse'] = fraction(energy[part][j], points)
                    row[key + '_fraction_of_target_energy'] = fraction(energy[part][j], energy['total'][j])
                    row[key + '_fraction_of_all_target_energy'] = fraction(energy[part][j], total_energy)
                for part in sums:
                    row['mean_' + part] = fraction(sums[part][j], points)
                channels.append(row)
            row = dict(**common, readout=mode, targets=TARGETS, all_target_energy_sum=total_energy)
            for part in energy:
                key = 'cross_signed' if part == 'cross' else part
                value = float(energy[part].sum())
                row[key + '_energy'] = value
                row[key + '_mean15_mse'] = fraction(value, points * TARGETS)
                row[key + '_fraction_of_all_target_energy'] = fraction(value, total_energy)
            pooled.append(row)
    pd.DataFrame(channels).to_csv(OUT / 'channel_decomposition.csv', index=False)
    pd.DataFrame(pooled).to_csv(OUT / 'pooled_decomposition.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started, phase, checks = time.perf_counter(), 'freeze', []
    write(OUT / 'status.json', dict(status='RUNNING'))
    try:
        frozen, threshold, targets = freeze()
        phase = 'cross_frozen_scores_and_thresholds'
        scores, added_mask = score_cross(threshold)
        phase = 'conditional_dc_ac_energy'
        decompose_train3(scores, added_mask, targets, checks)
        write(OUT / 'equation_checks.json', checks)
        for name, expected in frozen.items():
            assert sha(SOURCE / name) == expected, f'Input changed during diagnosis: {name}'
        assert sha(Path(__file__)) == sha(OUT / 'dc_diagnose.py')
        products = {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'status.json'}
        write(OUT / 'manifest.json', dict(source=str(SOURCE.relative_to(ROOT)), input_sha256=frozen,
            source_sha256=sha(Path(__file__)), artifact_sha256=products, python=sys.version, numpy=np.__version__,
            elapsed_seconds=time.perf_counter() - started, periods=PERIODS, target_names=targets,
            frozen_thresholds=threshold, hybrid_to_loo_threshold_ratio=threshold[HYBRID] / threshold[LOO],
            score='mean15_squared_residual', alarm_comparison='strictly_greater_than',
            subset='hybrid own-threshold alarm AND NOT LOO own-threshold alarm',
            dc_definition='Per-target residual mean of the complete aligned 2048-point window, before selection.',
            energy_identity='total = DC squared + AC squared + signed 2*DC*AC; sums over selected points.',
            fractions='Target fractions use target residual energy; pooled fractions use sum of all 15 target residual energies. Cross fractions may be negative.',
            interpretation='Post-hoc descriptive threshold crossing and residual decomposition only. No threshold rescue; candidate remains stopped.',
            original_candidate_decision='STOP_NORMAL_SCREEN_FAILED', gate_reevaluated=False,
            training=False, new_model_fits=0, forward_calls=0, threshold_updates=0,
            normal_only=True, attack_data_used=False, train4_used=False, atlas_evaluated=False))
        write(OUT / 'status.json', dict(status='COMPLETED', original_candidate_decision='STOP_NORMAL_SCREEN_FAILED'))
        print(json.dumps(dict(status='COMPLETED', output=str(OUT), thresholds=threshold)), flush=True)
    except Exception:
        write(OUT / 'equation_checks.json', checks)
        write(OUT / 'status.json', dict(status='FAILED', phase=phase, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
