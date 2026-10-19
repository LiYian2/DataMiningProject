"""Fixed LOO alarms, five attribution readouts, and the complete development atlas."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '4'
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = 'results/relations/normal-data-2021'
LOO = 'results/evidence_paths/path-ridge-v1'
ATLAS = 'results/observability/hai-cpu-v1'
OUT = 'results/next19/localization-pilot-v1'
ARMS = ('raw', 'rms', 'signature', 'inverse', 'glrt')
FILES = [f'experiments/next19/{s}' for s in
         ('localization_pilot.py', 'LOCALIZATION_PROTOCOL.md', 'localization.sbatch')]
FILES += ['experiments/evidence_paths/path_ridge.py', 'experiments/observability/common.py']
PERIODS = {f'{role}{r}': (r, a, b) for role, a, b in
           [('validation', 198656, 231424), ('calibration', 233472, 266240)] for r in (1, 2)}
PERIODS['train3'] = (3, 0, 124928)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def required_paths():
    inputs = [f'{DATA}/{s}' for s in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl')]
    inputs += [f'{DATA}/train{r}_real.npy' for r in (1, 2, 3)]
    inputs += [f'{ATLAS}/{s}' for s in ('status.json', 'case_specs.json', 'directions.npz')]
    inputs += [f'{LOO}/{s}' for s in ('status.json', 'manifest.json', 'model.npz', 'normal.csv',
               'thresholds.json', 'cases.csv', 'case_curves.npz', 'actual_response.csv',
               'case_score_summary.csv', 'case_specs.json', 'directions.npz')]
    inputs += [f'{LOO}/{period}_{suffix}.npy' for period in PERIODS for suffix in ('residuals', 'scores')]
    return dict(source_sha256=sorted(FILES), input_sha256=sorted(inputs))


def verify(root, frozen):
    for kind, names in required_paths().items():
        assert set(frozen[kind]) == set(names), kind
        for name in names:
            assert sha(root / name) == frozen[kind][name], name
    assert sha(Path(__file__)) == frozen['source_sha256']['experiments/next19/localization_pilot.py']


def module(root, name, path):
    spec = importlib.util.spec_from_file_location(name, root / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def exact(actual, expected, name, out, checks):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
        np.savez(out / 'failure_arrays.npz', actual=actual, expected=expected)
        write(out / 'failure_check.json', dict(check=name, actual_shape=list(actual.shape),
              expected_shape=list(expected.shape), actual_dtype=str(actual.dtype), expected_dtype=str(expected.dtype)))
        raise AssertionError(f'Exact replay failed: {name}')
    checks.append(dict(check=name, exact=True, shape=list(actual.shape)))


def close(actual, expected, name, out, checks):
    """Only algebraic identities, never historical inference replay."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    error = float(np.max(np.abs(actual - expected)))
    passed = bool(np.allclose(actual, expected, rtol=1e-10, atol=1e-12))
    checks.append(dict(check=name, algebra_pass=passed, max_abs_error=error, rtol=1e-10, atol=1e-12))
    if not passed:
        np.savez(out / 'failure_arrays.npz', actual=actual, expected=expected)
        raise AssertionError(f'Algebra check failed: {name}, error={error}')


def exact_table(actual, old_path, destination, checks):
    actual.to_csv(destination, index=False)
    try:
        pd.testing.assert_frame_equal(actual, csv(old_path), check_dtype=False, check_exact=True)
    except AssertionError:
        shutil.copy2(old_path, destination.with_name('failure_expected_' + destination.name))
        raise
    checks.append(dict(check=destination.name, table_fields_exact=True, rows=len(actual),
                       csv_bytes_equal=sha(destination) == sha(old_path)))


def geometry(real, model, lr, names, out, checks):
    """Fit normal error geometry; never refit the saved predictor or its scaler."""
    sx, sxx, se, see, n = np.zeros(29), np.zeros((29, 29)), np.zeros(15), np.zeros((15, 15)), 0
    for record in (1, 2):
        for start in range(0, 196608, 16384):
            x = np.asarray(real[record][start:start + 16384, :29], dtype=np.float64)
            e = lr.residuals(x, model)
            sx += x.sum(0); sxx += x.T @ x; se += e.sum(0); see += e.T @ e; n += len(x)
    assert n == 393216
    mean, error_mean = sx / n, se / n
    covariance = sxx / n - np.outer(mean, mean)
    error_cov = see / n - np.outer(error_mean, error_mean)
    loading = .01 * float(np.trace(error_cov)) / 15
    assert loading > 0 and np.isfinite(loading)
    g = error_cov + loading * np.eye(15)
    h = np.eye(15) - model['coefficient'][:15]
    rms2 = np.diag(see / n).copy()
    assert np.isfinite(rms2).all() and (rms2 > 0).all()  # No floor or dropped target.
    precision = np.linalg.solve(covariance + .001 * np.eye(29), np.eye(29))
    # Row convention: e = x_T - X B - b; target j has signature H[j, :].
    expected_h = precision[:15, :15] / np.diag(precision)[:15][None, :]
    close(h, expected_h, 'H_equals_precision_times_inverse_diagonal', out, checks)
    inverse = np.linalg.solve(h, np.eye(15))
    q = np.linalg.solve(covariance[15:, 15:] + .001 * np.eye(14), covariance[15:, :15])
    a = np.vstack((np.eye(15), np.zeros((14, 15)))) - model['coefficient']
    expected_a = np.vstack((np.eye(15), -q))
    close(a @ inverse, expected_a, 'inverse_equals_context_only_ridge_coefficients', out, checks)
    close(model['intercept'] @ inverse, mean[:15] - mean[15:] @ q,
          'inverse_equals_context_only_ridge_intercept', out, checks)
    whitened = np.linalg.solve(g, h.T)
    denominator = np.diag(h @ whitened).copy()
    assert (denominator > 0).all() and np.isfinite(denominator).all()
    norm2 = np.square(h).sum(1)
    gram = h @ h.T / np.sqrt(np.outer(norm2, norm2))
    white_gram = h @ whitened / np.sqrt(np.outer(denominator, denominator))
    sv = np.linalg.svd(h, compute_uv=False)
    assert sv[-1] > 0 and np.isfinite(inverse).all()
    context_signature = -model['coefficient'][15:]
    equivalent_target_shift = context_signature @ inverse
    close(equivalent_target_shift @ h, context_signature, 'context_target_ambiguity_identity', out, checks)
    np.savez(out / 'geometry.npz', H=h, H_inverse=inverse, residual_covariance=error_cov, G=g,
             G_inverse_H_transpose=whitened, signature_denominator=denominator, fit_rms2=rms2,
             fit_residual_mean=error_mean, H_singular_values=sv, absolute_cosine=np.abs(gram),
             whitened_absolute_cosine=np.abs(white_gram), context_signature=context_signature,
             equivalent_target_shift=equivalent_target_shift, context_only_coefficient=q)
    pd.DataFrame([dict(target_j=names[j], target_k=names[k], absolute_cosine=float(abs(gram[j, k])),
                       whitened_absolute_cosine=float(abs(white_gram[j, k])))
                  for j in range(15) for k in range(15)]).to_csv(out / 'signature_similarity.csv', index=False)
    pd.DataFrame([dict(context=names[15 + k], target=names[j], equivalent_target_delta=float(equivalent_target_shift[k, j]))
                  for k in range(14) for j in range(15)]).to_csv(out / 'context_ambiguity.csv', index=False)
    offdiagonal = ~np.eye(15, dtype=bool)
    write(out / 'geometry_certificate.json', dict(fit_points=n, ridge_alpha=.001,
          covariance_loading=loading, covariance_loading_fraction=.01, H_singular_values=sv.tolist(),
          H_condition=float(sv[0] / sv[-1]), G_condition=float(np.linalg.cond(g)),
          maximum_offdiagonal_absolute_cosine=float(np.max(np.abs(gram[offdiagonal]))),
          maximum_offdiagonal_whitened_cosine=float(np.max(np.abs(white_gram[offdiagonal]))),
          fit_residual_mean=error_mean.tolist(), target_response_diagonal=np.diag(h).tolist(),
          inverse_is_context_only_conditional_residual=True, context_faults_can_mimic_target_combinations=True))
    return dict(h=h, inverse=inverse, rms2=rms2, whitened=whitened, denominator=denominator, norm2=norm2)


def contributions(error, geo):
    result = dict(raw=np.square(error), rms=np.square(error) / geo['rms2'],
                  signature=np.square(error @ geo['h'].T) / geo['norm2'],
                  inverse=np.square(error @ geo['inverse']),
                  glrt=np.square(error @ geo['whitened']) / geo['denominator'])
    assert all(np.isfinite(x).all() and (x >= 0).all() for x in result.values())
    return result


def ranking_rows(spec, score, threshold, energies, support, targets):
    hit, rows = bool((score[:spec['duration']] > threshold).any()), []
    assert len(support) > 0
    for arm, values in energies.items():
        means = values[:spec['duration']].mean(0)
        order = np.argsort(-means, kind='stable')
        row = dict(spec, arm=arm, detector_hit=hit, support_size=len(support),
                   support_indices=json.dumps(support), top1=targets[order[0]],
                   target_rank=int(np.flatnonzero(order == spec['channel'])[0] + 1) if spec['channel'] is not None else None)
        for k in (1, 3, 5):
            overlap = len(set(order[:k]) & set(support)) / len(support)
            row[f'support_recall{k}'] = overlap
            row[f'joint_support_recall{k}'] = overlap if hit else 0.0
            row[f'top{k}_indices'] = json.dumps(order[:k].tolist())
            row[f'hit{k}'] = bool(spec['channel'] in order[:k]) if spec['channel'] is not None else None
            row[f'joint_hit{k}'] = bool(hit and spec['channel'] in order[:k]) if spec['channel'] is not None else None
        rows.append(row)
    return rows


def summarize_and_gate(table, checks, out):
    coordinate = table[table.channel.notna()].copy()
    assert all(coordinate.groupby('arm').size() == 600)
    assert coordinate.groupby(['arm', 'pattern']).size().eq(120).all()
    assert coordinate.groupby(['arm', 'target']).size().eq(40).all()
    metrics = ['hit1', 'hit3', 'hit5', 'joint_hit1', 'joint_hit3', 'joint_hit5']
    summaries = {}
    for label, keys in [('overall', ['arm']), ('by_shape', ['arm', 'pattern']),
                        ('by_target', ['arm', 'target']), ('by_background', ['arm', 'window']),
                        ('by_sign', ['arm', 'sign'])]:
        result = coordinate.groupby(keys, sort=True).agg(cases=('case_id', 'size'),
                  detected=('detector_hit', 'sum'), **{k: (k, 'mean') for k in metrics}).reset_index()
        result.to_csv(out / f'{label}.csv', index=False); summaries[label] = result
    dense = table[table.channel.isna()]
    assert all(dense.groupby('arm').size() == 80)
    dense.groupby(['arm', 'direction', 'pattern', 'sign'], sort=True).agg(
        cases=('case_id', 'size'), detected=('detector_hit', 'sum'),
        min_support=('support_size', 'min'), max_support=('support_size', 'max'),
        **{k: (k, 'mean') for k in ('support_recall1', 'support_recall3', 'support_recall5',
                                  'joint_support_recall1', 'joint_support_recall3', 'joint_support_recall5')}
        ).reset_index().to_csv(out / 'coordinated_summary.csv', index=False)
    overall = summaries['overall'].set_index('arm')
    by_target = summaries['by_target'].pivot(index='target', columns='arm', values='joint_hit1')
    by_shape = summaries['by_shape'].pivot(index='pattern', columns='arm', values='joint_hit1')
    counts = coordinate.groupby('arm').joint_hit1.sum().astype(int)
    shape_counts = coordinate.groupby(['pattern', 'arm']).joint_hit1.sum().unstack().astype(int)
    gain = float(overall.loc['glrt', 'joint_hit1'] - overall.loc['raw', 'joint_hit1'])
    target_nonworse = int((by_target.glrt >= by_target.raw).sum())
    gates = [dict(check='joint_hit1_gain_over_raw_at_least_5pp', value=gain,
                  count_difference=int(counts.glrt-counts.raw), passed=bool(counts.glrt-counts.raw >= 30)),
             dict(check='joint_hit1_not_below_RMS', value=float(overall.loc['glrt', 'joint_hit1']),
                  comparator=float(overall.loc['rms', 'joint_hit1']),
                  passed=bool(counts.glrt >= counts.rms)),
             dict(check='at_least_10_of_15_targets_nonworse_than_raw', value=target_nonworse, passed=target_nonworse >= 10)]
    for shape, values in by_shape.iterrows():
        delta = float(values.glrt - values.raw)
        difference = int(shape_counts.loc[shape, 'glrt'] - shape_counts.loc[shape, 'raw'])
        gates.append(dict(check=f'{shape}_joint_hit1_no_loss_over_5pp', value=delta,
                          count_difference=difference, passed=difference >= -6))
    gates.append(dict(check='all_replays_and_algebra_certificates_passed', passed=True))
    passed = all(g['passed'] for g in gates)
    write(out / 'gate.json', dict(candidate='glrt', development_only=True, new_method_success=False,
          decision='FREEZE_NEW_STRESS' if passed else 'STOP', passed=passed, checks=gates,
          original_detector_unchanged=True, eligible_coordinate_cases=600, coordinated_cases=80,
          alternative_arm_promotion=False))
    return passed


def main(root):
    out = root / OUT
    out.mkdir(parents=True, exist_ok=False)
    started, phase, case_id, checks, ranks = time.perf_counter(), 'freeze', None, [], []
    write(out / 'status.json', dict(status='RUNNING', slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    def stop(signum, _frame):
        raise TimeoutError(f'Signal {signum}: stop without retry or rule changes.')
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    signal.setitimer(signal.ITIMER_REAL, 240)
    try:
        freeze_path = root / 'experiments/next19/LOCALIZATION_FREEZE.json'
        frozen, freeze_sha = read(freeze_path), sha(freeze_path)
        verify(root, frozen)
        shutil.copy2(freeze_path, out / 'input_source_freeze.json')
        for name in FILES:
            destination = out / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(root / name, destination)
        lr = module(root, 'localization_old_ridge', 'experiments/evidence_paths/path_ridge.py')
        oc = module(root, 'localization_observability', 'experiments/observability/common.py')
        assert oc.WIDTH == 2048 and oc.HISTORY == 132 and lr.ALPHA == .001
        for folder in (DATA, LOO, ATLAS):
            assert read(root / folder / 'status.json')['status'] == 'COMPLETED'
        old_manifest = read(root / LOO / 'manifest.json')
        for name in FILES[-2:]:
            assert sha(root / name) == old_manifest['source_hashes'][name]
        columns = read(root / DATA / 'columns.json'); targets, names = columns['targets'], columns['base']
        assert len(targets) == 15 and len(names) == 29 and names[:15] == targets
        for name, digest in old_manifest['data_hashes'].items():
            assert name in frozen['input_sha256'] and frozen['input_sha256'][name] == digest, name
        with np.load(root / LOO / 'model.npz', allow_pickle=False) as archive:
            model = {name: archive[name] for name in archive.files}
        assert model['coefficient'].shape == (29, 15) and model['intercept'].shape == (15,)
        assert int(model['fit_examples']) == 393216 and np.array_equal(np.diag(model['coefficient'][:15]), np.zeros(15))
        real = {r: np.load(root / DATA / f'train{r}_real.npy', mmap_mode='r', allow_pickle=False) for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        phase = 'normal_geometry'
        geo = geometry(real, model, lr, names, out, checks)
        phase = 'normal_exact_replay'
        threshold = read(root / LOO / 'thresholds.json')['time']
        normal, normal_rows, normal_attribution = {}, [], []
        for period, (record, begin, end) in PERIODS.items():
            error = np.concatenate([lr.residuals(real[record][s:min(s + 8192, end)], model)
                                    for s in range(begin, end, 8192)])
            exact(error, np.load(root / LOO / f'{period}_residuals.npy', allow_pickle=False), period + '/residual', out, checks)
            score = np.square(error).mean(1); normal[period] = score
            exact(score, np.load(root / LOO / f'{period}_scores.npy', allow_pickle=False), period + '/score', out, checks)
            alarm = score > threshold
            normal_rows.append(dict(model=lr.MODEL, period=period, points=len(score), threshold=threshold,
                                    mean_score=float(score.mean()), normal_fpr=float(alarm.mean())))
            for arm, values in contributions(error, geo).items():
                winner = np.argmax(values, axis=1)
                for j, target in enumerate(targets):
                    normal_attribution.append(dict(period=period, arm=arm, target=target, points=len(score),
                        alarm_points=int(alarm.sum()), top1_points=int((winner == j).sum()),
                        alarm_top1_points=int(((winner == j) & alarm).sum()), mean_contribution=float(values[:, j].mean())))
        exact(np.asarray(np.quantile(np.concatenate([normal['calibration1'], normal['calibration2']]), .99)),
              np.asarray(threshold), 'frozen_threshold', out, checks)
        exact_table(pd.DataFrame(normal_rows), root / LOO / 'normal.csv', out / 'normal_replay.csv', checks)
        pd.DataFrame(normal_attribution).to_csv(out / 'normal_attribution.csv', index=False)
        specs = read(root / LOO / 'case_specs.json')
        for name in ('case_specs.json', 'directions.npz'):
            assert sha(root / LOO / name) == sha(root / ATLAS / name)
            shutil.copy2(root / LOO / name, out / name)
        assert len(specs) == 680 and [s['case_id'] for s in specs] == list(range(680))
        sf = pd.DataFrame(specs); coordinate = sf.channel.notna()
        assert coordinate.sum() == 600 and (~coordinate).sum() == 80
        assert set(sf.record) == {3} and set(sf.sign) == {-1, 1} and sf.window.nunique() == 4
        assert set(sf[coordinate].target) == set(targets)
        assert set(sf.pattern) == {'step8', 'step128', 'step512', 'ramp512', 'sine128'}
        with np.load(root / LOO / 'directions.npz', allow_pickle=False) as archive:
            vectors = {k: archive[k] for k in archive.files}
        saved = dict(np.load(root / LOO / 'case_curves.npz', allow_pickle=False))
        max_length = max(s['duration'] for s in specs) + oc.HISTORY
        errors = np.lib.format.open_memmap(out / 'case_residuals.npy', mode='w+', dtype=np.float64, shape=(680, max_length, 15))
        means = np.empty((680, len(ARMS), 15), dtype=np.float64)
        baseline_means = np.empty((680, 15), dtype=np.float64)
        old_cases, responses, score_rows, analytic, cache = [], [], [], [], {}
        data = dict(arrays={r: x[:, :15] for r, x in real.items()})
        phase = 'atlas_replay_and_attribution'
        for spec in specs:
            case_id = spec['case_id']; start, duration = spec['absolute_start'], spec['duration']
            clean15, changed15, begin, end = oc.changed_window(data, spec, vectors)
            clean = np.array(real[3][start - oc.HISTORY:start + oc.WIDTH], dtype=np.float32, order='C')
            assert np.array_equal(clean[:, :15], clean15)
            clean[:, 29:] = 0; changed = clean.copy(); changed[:, :15] = changed15
            if spec['window'] not in cache:
                cache[spec['window']] = lr.residuals(clean, model)
            clean_full = cache[spec['window']]; changed_full = lr.residuals(changed, model)
            full_delta = changed15.astype(np.float64) - clean15.astype(np.float64)
            close(changed_full - clean_full, full_delta @ geo['h'], f'case{case_id}/full_waveform_H_response', out, checks)
            error, baseline = changed_full[begin:end + oc.HISTORY], clean_full[begin:end + oc.HISTORY]
            delta = full_delta[begin:end]
            if spec['channel'] is not None:
                j = spec['channel']
                close(error[:duration, j] - baseline[:duration, j], delta[:, j],
                      f'case{case_id}/selected_unit_response', out, checks)
            score, clean_score = np.square(error).mean(1), np.square(baseline).mean(1)
            length = duration + oc.HISTORY
            assert int(saved['valid_lengths'][case_id]) == length
            exact(score, saved['scores'][case_id, :length], f'case{case_id}/score', out, checks)
            exact(clean_score, saved['baseline_scores'][case_id, :length], f'case{case_id}/clean_score', out, checks)
            exact(score > threshold, saved['scores'][case_id, :length] > threshold, f'case{case_id}/alarm', out, checks)
            values = contributions(error, geo)
            for ai, arm in enumerate(ARMS):
                means[case_id, ai] = values[arm][:duration].mean(0)
            baseline_means[case_id] = np.square(baseline[:duration]).mean(0)
            exact(means[case_id, 0], saved['event_mean_channel_energy'][case_id], f'case{case_id}/raw_mean_energy', out, checks)
            exact(baseline_means[case_id], saved['baseline_event_mean_channel_energy'][case_id], f'case{case_id}/baseline_mean_energy', out, checks)
            errors[case_id, :length] = error; errors[case_id, length:] = 0
            support = np.flatnonzero(np.any(delta != 0, axis=0)).tolist()
            nominal = np.flatnonzero(vectors[spec['direction']] != 0).tolist()
            if spec['channel'] is not None:
                assert support == nominal == [spec['channel']]
            ranks.extend(ranking_rows(spec, score, threshold, values, support, targets))
            analytic.append(dict(case_id=case_id, nominal_support=json.dumps(nominal), realized_support=json.dumps(support),
                                  full_response_max_abs_error=float(np.max(np.abs(changed_full-clean_full-full_delta@geo['h'])))))
            old_cases.extend(oc.case_metrics({lr.MODEL: score}, {lr.MODEL: values['raw']},
                              {lr.MODEL: clean_score}, {lr.MODEL: threshold}, spec, duration))
            responses.append(lr.response_metrics(error[:duration], baseline[:duration], delta, spec, oc.HISTORY))
            score_rows.append(dict(case_id=case_id, peak_score=float(score.max()), event_mean_score=float(score[:duration].mean()),
                                   baseline_event_mean_score=float(clean_score[:duration].mean())))
        errors.flush(); del errors
        exact_table(pd.DataFrame(old_cases), root / LOO / 'cases.csv', out / 'detector_cases_replay.csv', checks)
        exact_table(pd.DataFrame(responses), root / LOO / 'actual_response.csv', out / 'response_replay.csv', checks)
        exact_table(pd.DataFrame(score_rows), root / LOO / 'case_score_summary.csv', out / 'score_summary_replay.csv', checks)
        np.savez(out / 'event_attribution.npz', arms=np.asarray(ARMS), mean_contributions=means,
                 valid_lengths=saved['valid_lengths'], baseline_mean_raw_energy=baseline_means)
        pd.DataFrame(analytic).to_csv(out / 'response_certificate.csv', index=False)
        table = pd.DataFrame(ranks)
        assert len(table) == 3400 and not table.duplicated(['case_id', 'arm']).any()
        assert table.groupby('case_id').detector_hit.nunique().eq(1).all()
        table.to_csv(out / 'case_rankings.csv', index=False)
        write(out / 'checks.json', checks)
        phase = 'summary'
        passed = summarize_and_gate(table, checks, out)
        verify(root, frozen); assert sha(freeze_path) == freeze_sha
        (out / 'RESULTS.md').write_text('# Fixed-detector localization pilot\n\n'
            + ('FREEZE_NEW_STRESS' if passed else 'STOP')
            + ': development screen only; no new-method or causal-localization claim.\n\n'
            'All detector scores, thresholds and alarms replay exactly. GLRT is the only candidate; '
            'the inverse and other arms remain controls. All 600 coordinate and 80 coordinated cases are retained. '
            'A 15-of-15 coordinated support makes Recall@k uninformative. Event-mean ranking uses the known '
            'evaluation interval and is not an online localization guarantee. No attacks/train4 or neural forward.\n')
        write(out / 'manifest.json', dict(status='COMPLETED', candidate='glrt', development_gate_passed=passed,
            source_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
            source_sha256=frozen['source_sha256'], input_sha256=frozen['input_sha256'], freeze_sha256=freeze_sha,
            fit_geometry_points=393216, predictor_refit=False, scaler_refit=False, threshold_updates=0,
            detector_unchanged=True, frozen_threshold=threshold, normal_periods=5, cases=680, coordinate_cases=600, coordinated_cases=80,
            arms=list(ARMS), actual_neural_forward_calls=0, gpu_used=False, attack_data_used=False, train4_used=False,
            elapsed_seconds=time.perf_counter()-started, maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            numpy=np.__version__, pandas=pd.__version__,
            output_sha256={str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'status.json'}))
        write(out / 'status.json', dict(status='COMPLETED', development_gate_passed=passed,
                                       elapsed_seconds=time.perf_counter()-started))
        signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception:
        signal.setitimer(signal.ITIMER_REAL, 0)
        write(out / 'checks.json', checks)
        if ranks:
            pd.DataFrame(ranks).to_csv(out / 'partial_case_rankings.csv', index=False)
        write(out / 'status.json', dict(status='FAILED', phase=phase, case_id=case_id,
              traceback=traceback.format_exc(), automatic_retry=False))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not disable integrity checks.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--list-freeze-paths', action='store_true')
    args = parser.parse_args()
    if args.list_freeze_paths:
        print(json.dumps(required_paths(), indent=2))
    else:
        main(args.root.resolve())
