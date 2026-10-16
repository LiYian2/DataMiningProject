"""Frozen normal-only DC/AC readouts of existing CATCH and LOO predictions."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'results/relations/normal-data-2021'
REFERENCE = ROOT / 'results/evidence_paths/reference-2021-v1'
RIDGE = ROOT / 'results/evidence_paths/path-ridge-v1'
OUT = ROOT / 'results/evidence_paths/dc-readout-normal-v1'
WIDTH, FIT_END = 2048, 196608
PERIODS = {f'{role}{r}': (r, a, b)
           for role, a, b in [('validation', 198656, 231424),
                             ('calibration', 233472, 266240)] for r in (1, 2)}
PERIODS['train3'] = (3, 0, 124928)
READOUTS = ('reference', 'loo29', 'catch-ac-loo-dc', 'catch-ac-constant-dc', 'loo-dc-only')
GATE = dict(ac_periods=['validation1', 'validation2', 'train3'],
            maximum_catch_to_loo_ac_mse_ratio=0.9, maximum_hybrid_train3_fpr=0.02,
            calibration_periods=['calibration1', 'calibration2'], quantile=0.99,
            score='mean15_squared_residual', all_conditions_required=True)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def freeze():
    """Freeze normal inputs, predictor provenance and the decision rule before scoring."""
    expected_sources = json.loads((HERE / 'DC_READOUT_FREEZE.json').read_text())
    assert set(expected_sources) == {'dc_readout.py', 'DC_READOUT_PROTOCOL.md'}
    for name, expected in expected_sources.items():
        assert sha(HERE / name) == expected, f'Changed frozen source: {name}'
    for folder in (DATA, REFERENCE, RIDGE):
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
    ref = json.loads((REFERENCE / 'manifest.json').read_text())
    ridge = json.loads((RIDGE / 'manifest.json').read_text())
    assert ref['seed'] == 2021 and ref['evaluation_rng_base'] == 2021
    assert ref['updates'] == 1152 and ref['parameters'] == 386726720
    assert not ref['attack_data_used'] and not ref['train4_used']
    assert ref['data_manifest_sha256'] == sha(DATA / 'manifest.json')
    assert ridge['model'] == 'loo29-ridge' and ridge['fit_examples'] == 2 * FIT_END
    assert ridge['nominal_parameters'] == 435 and ridge['normal_only'] and not ridge['scaler_refit']
    assert not ridge['attack_data_used'] and not ridge['train4_used']
    assert ridge['fit_segments'] == {str(r): [0, FIT_END] for r in (1, 2)}
    assert ridge['periods'] == {p: list(bounds) for p, bounds in PERIODS.items()}
    paths = [HERE / n for n in ('dc_readout.py', 'DC_READOUT_PROTOCOL.md', 'DC_READOUT_FREEZE.json')]
    paths += [DATA / n for n in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl')]
    paths += [DATA / f'train{r}_real.npy' for r in (1, 2, 3)]
    paths += [REFERENCE / n for n in ('status.json', 'manifest.json', 'backbone_config.json',
                                     'checkpoint.pt', 'thresholds.json')]
    paths += [RIDGE / n for n in ('status.json', 'manifest.json', 'model.npz', 'thresholds.json')]
    for name, expected in ref['source_hashes'].items():
        path = REFERENCE / name
        assert sha(path) == expected
        paths.append(path)
    for relative, expected in ridge['source_hashes'].items():
        path = RIDGE / 'source' / relative
        assert sha(path) == expected
        paths.append(path)
    for period in PERIODS:
        paths += [REFERENCE / f'{period}_residuals.npy', REFERENCE / f'{period}_time_scores.npy',
                  RIDGE / f'{period}_residuals.npy', RIDGE / f'{period}_scores.npy']
    frozen = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}
    assert frozen[str((REFERENCE / 'checkpoint.pt').relative_to(ROOT))] == ref['checkpoint_sha256']
    # Only the normal-data entries are checked; the earlier atlas is not opened.
    for relative, expected in ridge['data_hashes'].items():
        if relative.startswith(str(DATA.relative_to(ROOT)) + '/'):
            assert frozen[relative] == expected
    for relative, expected in frozen.items():
        source = ROOT / relative
        if source.suffix in ('.py', '.md', '.json', '.sh', '.npz'):
            destination = OUT / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            assert sha(destination) == expected
    write(OUT / 'source_freeze.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        input_and_source_sha256=frozen, readouts=READOUTS, gate=GATE,
        shape_source='reference-2021-v1', level_source='path-ridge-v1',
        normal_only=True, attack_data_used=False, train4_used=False, new_model_fits=0))
    return frozen


def compose(x, catch_error, loo_error, constant):
    """All arrays use [window, time, target]; prediction means never use target truth."""
    catch_mean = catch_error.mean(1, keepdims=True)
    loo_mean = loo_error.mean(1, keepdims=True)
    x_mean = x.mean(1, keepdims=True)
    catch_ac_error = catch_error - catch_mean
    return dict(zip(READOUTS, (catch_error, loo_error,
        catch_ac_error + loo_mean,
        catch_ac_error + x_mean - constant[None, None, :],
        x - x_mean + loo_mean)))


def close_check(rows, period, name, actual, expected):
    difference = float(np.max(np.abs(actual - expected)))
    passed = bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-10))
    rows.append(dict(period=period, check=name, maximum_absolute_error=difference, passed=passed))
    write(OUT / 'equation_checks.json', rows)
    assert passed, f'{period}: {name} (max error {difference})'


def normal_readouts():
    columns = json.loads((DATA / 'columns.json').read_text())
    targets = columns['targets']
    assert len(targets) == 15 and columns['base'][:15] == targets and len(columns['base']) == 29
    real = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 2, 3)}
    assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
    assert len(real[3]) // WIDTH * WIDTH == PERIODS['train3'][2]
    # A fixed normal-fit constant comparator, not a new regression/model fit.
    constant = sum(np.asarray(real[r][:FIT_END, :15], dtype=np.float64).sum(0)
                   for r in (1, 2)) / (2 * FIT_END)
    np.save(OUT / 'fit_constant.npy', constant)
    with np.load(RIDGE / 'model.npz') as saved:
        coefficient, intercept = saved['coefficient'], saved['intercept']
        assert int(saved['fit_examples']) == 2 * FIT_END
    assert coefficient.shape == (29, 15) and intercept.shape == (15,)
    assert coefficient.dtype == intercept.dtype == np.float64
    assert np.isfinite(coefficient).all() and np.isfinite(intercept).all() and np.isfinite(constant).all()
    assert np.array_equal(np.diag(coefficient[:15]), np.zeros(15))
    write(OUT / 'model_checks.json', dict(loo_self_coefficients_exactly_zero=True,
        constant_fit_rows=2 * FIT_END, constant_fit_segments={str(r): [0, FIT_END] for r in (1, 2)},
        reference_seed=2021, new_regression_fits=0, new_catch_forward_calls=0))
    scores, channels, pooled, checks = {}, [], [], []
    for period, (record, a, b) in PERIODS.items():
        assert (b - a) % WIDTH == 0 and b <= len(real[record])
        values = np.asarray(real[record][a:b, :29], dtype=np.float64).reshape(-1, WIDTH, 29)
        x = values[:, :, :15]
        original_c = np.load(REFERENCE / f'{period}_residuals.npy')
        original_l = np.load(RIDGE / f'{period}_residuals.npy')
        assert original_c.shape == x.shape and original_c.dtype == np.float32
        assert original_l.shape == (b-a, 15) and original_l.dtype == np.float64
        catch_error, loo_error = original_c.astype(np.float64), original_l.reshape(x.shape)
        assert np.isfinite(values).all() and np.isfinite(catch_error).all() and np.isfinite(loo_error).all()
        errors = compose(x, catch_error, loo_error, constant)
        # Explicit prediction definitions independently check the residual algebra.
        catch_prediction, loo_prediction = x - catch_error, x - loo_error
        catch_ac = catch_prediction - catch_prediction.mean(1, keepdims=True)
        loo_dc = loo_prediction.mean(1, keepdims=True)
        close_check(checks, period, 'loo_mean_from_other_channels', loo_dc[:, 0],
                    values.mean(1) @ coefficient + intercept)
        for name, prediction in [('catch-ac-loo-dc', catch_ac + loo_dc),
                                 ('catch-ac-constant-dc', catch_ac + constant[None, None, :]),
                                 ('loo-dc-only', np.broadcast_to(loo_dc, x.shape))]:
            close_check(checks, period, name + '_definition', errors[name], x - prediction)
        scores[period] = {}
        components = {}
        for name, error in errors.items():
            assert np.isfinite(error).all()
            np.save(OUT / f'{name}_{period}_residuals.npy', error)
            score = np.square(error).mean(2).reshape(-1)
            scores[period][name] = score
            np.save(OUT / f'{name}_{period}_scores.npy', score)
            if name in ('reference', 'loo29'):
                old = REFERENCE / f'{period}_time_scores.npy' if name == 'reference' else RIDGE / f'{period}_scores.npy'
                assert np.array_equal(score, np.load(old)), f'{period} {name}: original score replay failed'
            means = error.mean(1, keepdims=True)
            mse = np.square(error).mean((0, 1))
            dc = np.square(means[:, 0]).mean(0)
            ac = np.square(error - means).mean((0, 1))
            close_check(checks, period, name + '_mse_decomposition', mse, dc + ac)
            components[name] = dict(mse=mse, dc=dc, ac=ac)
            for j, target in enumerate(targets):
                channels.append(dict(readout=name, period=period, target=target, windows=len(error),
                    mse=float(mse[j]),dc_mse=float(dc[j]),ac_mse=float(ac[j]),
                    mean_residual=float(error[:, :, j].mean())))
            pooled.append(dict(readout=name, period=period, points=b-a, windows=len(error),
                mse=float(mse.mean()), dc_mse=float(dc.mean()), ac_mse=float(ac.mean())))
        close_check(checks, period, 'hybrid_dc_equals_loo_dc', components['catch-ac-loo-dc']['dc'], components['loo29']['dc'])
        close_check(checks, period, 'hybrid_ac_equals_reference_ac', components['catch-ac-loo-dc']['ac'], components['reference']['ac'])
    pd.DataFrame(channels).to_csv(OUT / 'channel_decomposition.csv', index=False)
    pd.DataFrame(pooled).to_csv(OUT / 'pooled_decomposition.csv', index=False)
    return scores, pooled


def calibrate_and_decide(scores, pooled):
    thresholds = {name: float(np.quantile(np.r_[scores['calibration1'][name],
                           scores['calibration2'][name]], GATE['quantile'])) for name in READOUTS}
    assert thresholds['reference'] == json.loads((REFERENCE / 'thresholds.json').read_text())['time']
    assert thresholds['loo29'] == json.loads((RIDGE / 'thresholds.json').read_text())['time']
    write(OUT / 'thresholds.json', dict(score=GATE['score'], quantile=GATE['quantile'],
        calibration_periods=GATE['calibration_periods'], values=thresholds, original_thresholds_exact=True))
    metrics = []
    for period, by_model in scores.items():
        for name, score in by_model.items():
            alarm = score > thresholds[name]
            episodes = int(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum())
            metrics.append(dict(readout=name, period=period, points=len(score), threshold=thresholds[name],
                mean_score=float(score.mean()), normal_fpr=float(alarm.mean()), alarm_episodes=episodes,
                alarm_episodes_per_hour=episodes / (len(score) / 3600)))
    pd.DataFrame(metrics).to_csv(OUT / 'normal_scores.csv', index=False)
    ac = {(r['readout'], r['period']): r['ac_mse'] for r in pooled}
    conditions = []
    for period in GATE['ac_periods']:
        c, r = ac['reference', period], ac['loo29', period]
        conditions.append(dict(condition='reference_ac_mse_at_most_0.9_loo', period=period,
            reference_ac_mse=c, loo_ac_mse=r, ratio=c/r if r else None,
            passed=bool(c <= GATE['maximum_catch_to_loo_ac_mse_ratio'] * r)))
    fpr = next(r['normal_fpr'] for r in metrics if r['readout'] == 'catch-ac-loo-dc' and r['period'] == 'train3')
    conditions.append(dict(condition='hybrid_train3_fpr_at_most_0.02', normal_fpr=fpr,
                           passed=bool(fpr <= GATE['maximum_hybrid_train3_fpr'])))
    passed = all(row['passed'] for row in conditions)
    write(OUT / 'gate.json', dict(rule=GATE, conditions=conditions, passed=passed,
        decision='PASS_REQUIRES_SEPARATE_ATLAS_FREEZE' if passed else 'STOP_NORMAL_SCREEN_FAILED',
        exploratory=True, attacks_evaluated=False, atlas_evaluated=False))
    return passed


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    wall, cpu, phase = time.perf_counter(), time.process_time(), 'freeze'
    write(OUT / 'status.json', dict(status='RUNNING', host=os.uname().nodename))
    try:
        frozen = freeze()
        phase = 'normal_readouts'; scores, pooled = normal_readouts()
        phase = 'normal_calibration_and_fixed_gate'; passed = calibrate_and_decide(scores, pooled)
        for relative, expected in frozen.items():
            assert sha(ROOT / relative) == expected, f'Changed frozen input: {relative}'
        products = {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'status.json'}
        write(OUT / 'manifest.json', dict(source_freeze_sha256=sha(OUT / 'source_freeze.json'),
            artifact_sha256=products, elapsed_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
            python=sys.version, numpy=np.__version__, readouts=READOUTS, reference_seed=2021,
            shape_source='reference-2021-v1', level_source='path-ridge-v1', gate_passed=passed,
            normal_only=True, new_model_fits=0, forward_calls=0, train4_used=False, attack_data_used=False,
            atlas_evaluated=False, original_scores_and_thresholds_exact=True,
            inference='Candidate requires one existing CATCH forward per window plus the frozen linear mean readout.',
            interpretation='Exploratory normal-data triage. Reference AC remains target-dependent; no arbitrary target-exclusion claim.'))
        write(OUT / 'status.json', dict(status='COMPLETED', gate_passed=passed))
        print((OUT / 'gate.json').read_text(), flush=True)
    except Exception:
        write(OUT / 'status.json', dict(status='FAILED', phase=phase, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
