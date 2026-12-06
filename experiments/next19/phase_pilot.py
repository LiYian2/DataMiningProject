"""Normal-only timing-relation pilot: fixed linear operators and circular shifts."""
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '4'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/relations/normal-data-2021'
LOO = ROOT / 'results/evidence_paths/path-ridge-v1'
OUT = ROOT / 'results/next19/phase-cpu-v1'
WIDTH, FIT_END, SHRINK = 2048, 196608, .01
PERIODS = {f'{role}{r}': (r, a, b) for role, a, b in
           [('validation', 198656, 231424), ('calibration', 233472, 266240)] for r in (1, 2)}
PERIODS['train3'] = (3, 0, 124928)
ARMS = ['time_loo', 'shared_real', 'shared_complex', 'frequency_real', 'frequency_complex', 'power_profile']
SOURCE = [f'experiments/next19/{n}' for n in ('phase_pilot.py', 'phase_cpu.sbatch', 'PHASE_PROTOCOL.md')]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def required_paths():
    data = ['status.json', 'manifest.json', 'columns.json', 'scaler.pkl'] + [f'train{r}_real.npy' for r in (1, 2, 3)]
    loo = ['status.json', 'manifest.json', 'model.npz', 'thresholds.json'] + [f'{p}_residuals.npy' for p in PERIODS]
    return {'source_sha256': SOURCE, 'input_sha256':
            [str((DATA / n).relative_to(ROOT)) for n in data] + [str((LOO / n).relative_to(ROOT)) for n in loo]}


def verify(frozen):
    required = required_paths()
    for group in required:
        assert set(frozen[group]) == set(required[group])
        for name, digest in frozen[group].items():
            assert sha(ROOT / name) == digest, name


def specifications():
    rows = []
    for window in np.linspace(1, 59, 8, dtype=int):
        for shift in (-64, -16, 16, 64):
            for target in list(range(15)) + [None]:
                rows.append(dict(case_id=len(rows), family='common_shift' if target is None else 'target_shift',
                                 target=target, shift=shift, window=int(window), start=int(window) * WIDTH))
    assert len(rows) == 512
    return rows


def intervene(clean, spec):
    assert clean.shape == (WIDTH, 29) and clean.dtype == np.float32
    changed = clean.copy()
    j = spec['target']
    if j is None:
        changed[:] = np.roll(clean, spec['shift'], axis=0)
    else:
        changed[:, j] = np.roll(clean[:, j], spec['shift'])
    return changed


def coefficients(covariance, complex_values):
    """Column j predicts target j; no self coefficient at any frequency."""
    c = np.asarray(covariance if complex_values else covariance.real)
    if c.ndim == 2:
        c = c[None]
    regularizer = SHRINK * np.trace(c, axis1=1, axis2=2).real / 29
    regularizer = np.where(regularizer > 0, regularizer, 1.)
    w = np.zeros((len(c), 29, 15), dtype=c.dtype)
    for j in range(15):
        other = np.flatnonzero(np.arange(29) != j)
        a = c[:, other][:, :, other] + regularizer[:, None, None] * np.eye(28)
        w[:, other, j] = np.linalg.solve(a, c[:, other, j, None])[..., 0]
    assert np.array_equal(w[:, np.arange(15), np.arange(15)], np.zeros((len(c), 15)))
    assert np.isfinite(w).all()
    return w


def shared_complex_coefficients(shared, endpoints):
    """Minimize actual real time-domain MSE; irfft endpoints have no imaginary output."""
    regularizer = SHRINK * np.trace(shared).real / 29
    regularizer = regularizer if regularizer > 0 else 1.
    w = np.zeros((1, 29, 15), dtype=np.complex128)
    for j in range(15):
        other = np.flatnonzero(np.arange(29) != j)
        c = shared[np.ix_(other, other)]
        endpoint = endpoints[np.ix_(other, other)]
        rr, ii = c.real, c.imag
        block = np.block([[rr, -ii], [ii, rr-endpoint]]) + regularizer * np.eye(56)
        rhs = np.concatenate([shared[other, j].real, shared[other, j].imag])
        solution = np.linalg.solve(block, rhs)
        w[0, other, j] = solution[:28] + 1j * solution[28:]
    assert np.array_equal(w[:, np.arange(15), np.arange(15)], np.zeros((1, 15)))
    assert np.isfinite(w).all()
    return w


def fit_operators(real):
    blocks = np.concatenate([np.asarray(real[r][:FIT_END, :29], dtype=np.float64).reshape(-1, WIDTH, 29)
                             for r in (1, 2)])
    assert blocks.shape == (192, WIDTH, 29)
    mean = blocks.mean((0, 1))
    f = np.fft.rfft(blocks - mean, axis=1, norm='ortho')
    covariance = np.einsum('nfi,nfj->fij', f.conj(), f, optimize=True) / len(f)
    weights = np.full(WIDTH // 2 + 1, 2.); weights[[0, -1]] = 1
    shared = np.einsum('f,fij->ij', weights, covariance) / WIDTH
    time_covariance = np.einsum('nli,nlj->ij', blocks-mean, blocks-mean, optimize=True) / (len(blocks)*WIDTH)
    assert np.allclose(shared.real, time_covariance, rtol=1e-11, atol=1e-11)
    model = {'mean': mean}
    for name, c, complex_values in [('shared_real', shared, False),
                                    ('frequency_real', covariance, False), ('frequency_complex', covariance, True)]:
        w = coefficients(c, complex_values)
        if len(w) > 1 and complex_values:
            assert np.max(np.abs(w[[0, -1]].imag)) == 0
        model[name] = w
    model['shared_complex'] = shared_complex_coefficients(shared, covariance[[0, -1]].real.sum(0) / WIDTH)
    profile = np.log1p(np.abs(f[:, :, :15]) ** 2)
    model['power_mean'] = profile.mean(0)
    model['power_sd'] = np.maximum(profile.std(0), 1e-6)
    return model


def errors(x, model, loo):
    values = np.asarray(x, dtype=np.float64)
    f = np.fft.rfft(values - model['mean'], axis=0, norm='ortho')
    result = {'time_loo': values[:, :15] - (values @ loo['coefficient'] + loo['intercept'])}
    for arm in ARMS[1:-1]:
        prediction_f = np.einsum('fi,fij->fj', f, np.broadcast_to(model[arm], (1025, 29, 15)), optimize=True)
        prediction_f[[0, -1]] = prediction_f[[0, -1]].real
        prediction = np.fft.irfft(prediction_f, n=WIDTH, axis=0, norm='ortho') + model['mean'][:15]
        result[arm] = values[:, :15] - prediction
    result['power_profile'] = (np.log1p(np.abs(f[:, :15]) ** 2) - model['power_mean']) / model['power_sd']
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def summary_row(error):
    contribution = np.square(error).mean(0)
    return float(contribution.mean()), contribution


def numeric_certificate(clean, spec, changed):
    j = spec['target']
    selected = list(range(29)) if j is None else [j]
    for k in range(29):
        if k in selected:
            assert np.array_equal(np.sort(changed[:, k]), np.sort(clean[:, k]))
        else:
            assert np.array_equal(changed[:, k], clean[:, k])
    f0, f1 = [np.abs(np.fft.rfft(x.astype(np.float64), axis=0, norm='ortho')) for x in (clean, changed)]
    relative = float(np.max(np.abs(f1 - f0)) / max(1., float(f0.max())))
    assert relative < 1e-12, relative
    delta = changed.astype(np.float64) - clean
    dose = float(np.sqrt(np.square(delta[:, selected]).mean()))
    return dict(marginal_values_exact=True, unmodified_columns_exact=True,
                fourier_magnitude_relative_error=relative, changed_rms=dose,
                nonzero_change=bool(np.any(delta != 0)), changed_channels=len(selected))


def gate(normal, cases):
    candidate = 'frequency_complex'
    positive = cases[cases.family == 'target_shift']
    rates = positive.groupby('arm').new_alarm.mean()
    counts = positive.groupby('arm').new_alarm.sum()
    controls = ['time_loo', 'shared_real', 'shared_complex', 'frequency_real']
    checks = []
    for period in ('validation1', 'validation2', 'train3'):
        value = float(normal[(normal.arm == candidate) & (normal.period == period)].window_fpr.iloc[0])
        checks.append(dict(check='normal_window_fpr', period=period, value=value, limit=.10, passed=value <= .10))
    for arm in controls:
        gain = float(rates[candidate] - rates[arm])
        count_gain = int(counts[candidate] - counts[arm])
        checks.append(dict(check='new_window_alarm_gain', control=arm, value=gain, limit=.05,
                           count_gain=count_gain, required_count_gain=24, denominator=480, passed=count_gain >= 24))
    by_target = positive.groupby(['arm', 'target']).new_alarm.mean().unstack(0)
    nonworse = int((by_target[candidate] >= by_target['time_loo']).sum())
    checks.append(dict(check='targets_nonworse_than_time_loo', value=nonworse, limit=10, passed=nonworse >= 10))
    by_shift = positive.groupby(['arm', 'shift']).new_alarm.mean().unstack(0)
    shift_counts = positive.groupby(['arm', 'shift']).new_alarm.sum().unstack(0)
    for shift in (-64, -16, 16, 64):
        delta = float(by_shift.loc[shift, candidate] - by_shift.loc[shift, 'time_loo'])
        count_delta = int(shift_counts.loc[shift, candidate] - shift_counts.loc[shift, 'time_loo'])
        checks.append(dict(check='shift_not_materially_worse', shift=shift, value=delta, limit=-.05,
                           count_delta=count_delta, minimum_count_delta=-6, denominator=120, passed=count_delta >= -6))
    return dict(candidate=candidate, decision='ELIGIBLE_FOR_NONCIRCULAR_CONFIRMATION' if all(c['passed'] for c in checks) else 'STOP',
                checks=checks, meaning='Development entrance only; no real-attack or algorithm-firstness claim.')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started, phase, case_id, rows = time.perf_counter(), 'freeze', None, []
    write(OUT / 'status.json', dict(status='RUNNING'))
    def stop(signum, frame):
        raise TimeoutError(f'Signal {signum}; fixed budget, no automatic restart')
    signal.signal(signal.SIGALRM, stop); signal.signal(signal.SIGTERM, stop)
    signal.setitimer(signal.ITIMER_REAL, 540)
    try:
        freeze_path = ROOT / 'experiments/next19/PHASE_FREEZE.json'
        frozen = read(freeze_path); verify(frozen)
        shutil.copy2(freeze_path, OUT / 'input_source_freeze.json')
        for name in SOURCE:
            destination = OUT / 'source' / name; destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        assert read(DATA / 'status.json')['status'] == read(LOO / 'status.json')['status'] == 'COMPLETED'
        columns = read(DATA / 'columns.json')
        assert len(columns['targets']) == 15 and columns['base'][:15] == columns['targets']
        real = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 2, 3)}
        with np.load(LOO / 'model.npz', allow_pickle=False) as z:
            loo = {k: z[k] for k in z.files}
        assert loo['coefficient'].shape == (29, 15)
        checks = []
        # Match the original8192-row BLAS support before changing evaluation granularity.
        for period, (record, a, b) in PERIODS.items():
            replay = np.concatenate([np.asarray(real[record][s:min(s+8192, b), :15], dtype=np.float64) -
                       (np.asarray(real[record][s:min(s+8192, b), :29], dtype=np.float64) @ loo['coefficient'] + loo['intercept'])
                       for s in range(a, b, 8192)])
            expected = np.load(LOO / f'{period}_residuals.npy', allow_pickle=False)
            if not np.array_equal(replay, expected):
                np.savez(OUT / 'failed_loo_replay.npz', actual=replay, expected=expected)
                raise AssertionError(f'Original LOO replay differs: {period}')
            checks.append(dict(check='original_loo_replay', period=period, exact=True))
        phase = 'fit_frequency_operators'
        model = fit_operators(real); np.savez(OUT / 'operators.npz', **model)
        write(OUT / 'capacity.json', dict(fit_windows=192, fit_points=393216, shrink=SHRINK,
            mean_parameters=29, coefficient_real_parameters=dict(time_loo=435, shared_real=420, shared_complex=840,
              frequency_real=430500, frequency_complex=860160),
            warning='Frequency-specific linear operators are circular multichannel time-domain filters; capacity is not matched to shared/time coefficients.'))
        phase = 'normal_evaluation'
        scores, normal_rows = {}, []
        for period, (record, a, b) in PERIODS.items():
            vectors = []
            for start in range(a, b, WIDTH):
                result = errors(real[record][start:start+WIDTH, :29], model, loo)
                vectors.append([summary_row(result[arm])[0] for arm in ARMS])
            scores[period] = np.array(vectors)
        limits = np.quantile(np.concatenate([scores[f'calibration{r}'] for r in (1, 2)]), .95, axis=0)
        assert np.isfinite(limits).all() and (limits > 0).all()
        write(OUT / 'thresholds.json', dict(zip(ARMS, map(float, limits))))
        np.savez(OUT / 'window_scores.npz', **scores)
        for period, values in scores.items():
            for index, arm in enumerate(ARMS):
                normal_rows.append(dict(period=period, arm=arm, windows=len(values), threshold=float(limits[index]),
                    mean_score=float(values[:, index].mean()), alarms=int((values[:, index] > limits[index]).sum()),
                    window_fpr=float((values[:, index] > limits[index]).mean())))
        normal = pd.DataFrame(normal_rows); normal.to_csv(OUT / 'normal.csv', index=False)
        specs = specifications(); write(OUT / 'case_specs.json', specs)
        phase = 'paired_timing_probes'
        timelines = np.empty((len(specs), 5, WIDTH), dtype=np.float64)
        contributions = np.empty((len(specs), 6, 15), dtype=np.float64)
        certificates, cache = [], {}
        for spec in specs:
            case_id = spec['case_id']; start = spec['start']; j = spec['target']
            clean = np.asarray(real[3][start:start+WIDTH, :29]).copy()
            if start not in cache:
                cache[start] = errors(clean, model, loo)
            changed = intervene(clean, spec)
            cert = numeric_certificate(clean, spec, changed)
            certificates.append(dict(spec, **cert))
            altered = errors(changed, model, loo)
            for index, arm in enumerate(ARMS):
                value, contrib = summary_row(altered[arm]); baseline, _ = summary_row(cache[start][arm])
                contributions[case_id, index] = contrib
                alarm, clean_alarm = value > limits[index], baseline > limits[index]
                order = np.argsort(-contrib, kind='stable')
                row = dict(spec, arm=arm, score=value, clean_score=baseline, threshold=float(limits[index]),
                    alarm=bool(alarm), clean_alarm=bool(clean_alarm), new_alarm=bool(alarm and not clean_alarm),
                    changed_rms=cert['changed_rms'], nonzero_change=cert['nonzero_change'],
                    score_delta=value-baseline,
                    rank=(int(np.flatnonzero(order == j)[0]) + 1) if j is not None else None,
                    joint_hit1=bool(alarm and order[0] == j) if j is not None else None)
                if arm != 'power_profile':
                    timeline = np.square(altered[arm]).mean(1); timelines[case_id, index] = timeline
                    clean_timeline = np.square(cache[start][arm]).mean(1)
                    near = (np.arange(WIDTH)-spec['shift']+64) % WIDTH < 128
                    row.update(seam_points=int(near.sum()), seam_mean_score=float(timeline[near].mean()),
                               away_mean_score=float(timeline[~near].mean()),
                               clean_seam_mean_score=float(clean_timeline[near].mean()),
                               clean_away_mean_score=float(clean_timeline[~near].mean()),
                               seam_mean_score_delta=float((timeline-clean_timeline)[near].mean()),
                               away_mean_score_delta=float((timeline-clean_timeline)[~near].mean()),
                               seam_energy_fraction=float(timeline[near].sum()/timeline.sum()) if timeline.sum() > 0 else 0.)
                if spec['family'] == 'common_shift' or arm == 'power_profile':
                    relative = abs(value-baseline)/max(1., abs(baseline))
                    assert relative < 1e-10, (arm, spec, relative)
                    row['invariance_relative_error'] = relative
                rows.append(row)
            if case_id % 64 == 0:
                write(OUT / 'progress.json', dict(phase=phase, case_id=case_id, elapsed_seconds=time.perf_counter()-started))
        frame = pd.DataFrame(rows); frame.to_csv(OUT / 'cases.csv', index=False)
        pd.DataFrame(certificates).to_csv(OUT / 'certificates.csv', index=False)
        np.save(OUT / 'case_timeline_scores.npy', timelines); np.save(OUT / 'case_contributions.npy', contributions)
        for name, keys in [('by_arm.csv', ['arm', 'family']), ('by_target.csv', ['arm', 'target']),
                           ('by_shift.csv', ['arm', 'family', 'shift']), ('by_background.csv', ['arm', 'family', 'window'])]:
            frame.groupby(keys, dropna=False).agg(cases=('case_id', 'size'), alarm_rate=('alarm', 'mean'),
                new_alarm_rate=('new_alarm', 'mean'), mean_score_delta=('score_delta', 'mean'),
                mean_dose=('changed_rms', 'mean')).reset_index().to_csv(OUT / name, index=False)
        assert len(frame) == 3072 and len(certificates) == 512
        write(OUT / 'gate.json', gate(normal, frame))
        write(OUT / 'checks.json', checks + [dict(check='all_column_multisets_preserved', cases=512, exact=True),
            dict(check='power_and_common_shift_score_invariance', tolerance=1e-10, passed=True)])
        verify(frozen)
        write(OUT / 'manifest.json', dict(source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            source_sha256=frozen['source_sha256'], input_sha256=frozen['input_sha256'], freeze_sha256=sha(freeze_path),
            output_sha256={str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file() and p.name != 'status.json'},
            arms=ARMS, cases=512, targeted_cases=480, common_shift_cases=32, rows=3072, candidate='frequency_complex',
            python=sys.version, numpy=np.__version__, pandas=pd.__version__, calibration_windows=32, quantile=.95,
            elapsed_seconds=time.perf_counter()-started, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            attack_data_used=False, train4_used=False, neural_training=False, gpu_used=False))
        write(OUT / 'status.json', dict(status='COMPLETED', decision=read(OUT/'gate.json')['decision']))
        signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if rows:
            pd.DataFrame(rows).to_csv(OUT / 'partial_cases.csv', index=False)
        write(OUT / 'status.json', dict(status='FAILED', phase=phase, case_id=case_id, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    assert __debug__
    if '--list-freeze-paths' in sys.argv:
        print(json.dumps(required_paths(), indent=2))
    else:
        main()
