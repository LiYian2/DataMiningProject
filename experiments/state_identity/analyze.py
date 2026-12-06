"""Frozen normal/synthetic 2x2 analysis. No checkpoint, forward, attack or train4.

All four cells and both external references remain in the output. Only cell 11
can pass the prospective gate; crossed thresholds are descriptive diagnostics.
"""
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'results/state_identity'
OUT = BASE / 'summary-v1'
DATA = ROOT / 'results/relations/normal-data-2021'
ATLAS = ROOT / 'results/observability/hai-cpu-v1'
ARMS = ('00', '10', '01', '11')
FOLDERS = {arm: BASE / f'{arm}-2021-v1' for arm in ARMS}
FOLDERS.update({'historical-hidden-fixed': ROOT / 'results/evidence_paths/path-hidden-fixed-2021-v1',
                'loo29': ROOT / 'results/evidence_paths/path-ridge-v1'})
PERIODS = ('validation1', 'validation2', 'calibration1', 'calibration2', 'train3')
TRANSFER = ('validation1', 'validation2', 'train3')
SHAPES = ('step8', 'step128', 'step512', 'ramp512', 'sine128')
LONG, SHORT = ('step512', 'ramp512'), ('step8', 'step128', 'sine128')
CASE_METRICS = ['coverage', 'preexisting_coverage', 'new_coverage', 'onset5_new_coverage',
    'interior132_new_coverage', 'post132_new_coverage', 'hit', 'target_hit1', 'target_hit3', 'joint_hit1']
RESPONSE_METRICS = ['response_energy_ratio', 'selected_target_response_ratio',
                    'other_targets_response_ratio', 'interior132_response_energy_ratio']
INPUTS, CHECKS = {}, []


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def remember(path):
    key, digest = str(path.relative_to(ROOT)), sha(path)
    if key in INPUTS:
        assert INPUTS[key] == digest, f'Input changed: {key}'
    INPUTS[key] = digest
    return path


def read_json(path):
    return json.loads(remember(path).read_text())


def read_csv(path):
    return pd.read_csv(remember(path), dtype={'arm': str, 'model': str}, float_precision='round_trip')


def array(path):
    return np.load(remember(path), allow_pickle=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def close(name, actual, expected):
    passed = bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-10))
    CHECKS.append(dict(check=name, passed=passed, maximum_absolute_error=float(np.max(np.abs(actual-expected)))))
    assert passed, name


def require_finite(frame, columns):
    assert np.isfinite(frame[columns].to_numpy(dtype=float)).all(), columns


def contracts():
    freeze = read_json(HERE / 'FREEZE.json')
    for relative, expected in freeze['source'].items():
        assert sha(remember(ROOT / relative)) == expected, f'Changed frozen source: {relative}'
    assert read_json(BASE / 'preflight-v1/status.json')['status'] == 'COMPLETED'
    assert sha(remember(BASE / 'preflight-v1/FREEZE.json')) == sha(HERE / 'FREEZE.json')
    preflight = read_json(BASE / 'preflight-v1/checks.json')
    matching = read_json(BASE / 'preflight-v1/matching.json')
    assert matching['same_initial_state'] and matching['same_rng_consumption']
    assert {row['arm'] for row in preflight} == set(ARMS) and len(preflight) == 4
    for row in preflight:
        assert all(row[k] for k in ('target_replacements_exact', 'conditioning_inputs_equal',
                                   'paired_initial_id_forward_exact', 'state_unchanged'))
        assert row['blocked_attention_mass_max'] == 0
        assert row['parameters'] == 386735936
        assert np.isfinite([row['loss'], row['gradient_norm']]).all()
    targets = read_json(DATA / 'columns.json')['targets']
    assert len(targets) == len(set(targets)) == 15
    data_manifest = read_json(DATA / 'manifest.json')
    assert data_manifest['normal_only'] and not data_manifest['train4_used']
    assert sha(remember(DATA / 'scaler.pkl')) == data_manifest['scaler_sha256']
    with (DATA / 'scaler.pkl').open('rb') as stream:
        scaler = pickle.load(stream)
    assert list(scaler.feature_names_in_[:15]) == targets and int(scaler.n_samples_seen_) == 393216
    assert np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all()
    specs = pd.DataFrame(read_json(ATLAS / 'case_specs.json')).sort_values('case_id').reset_index(drop=True)
    assert specs.case_id.tolist() == list(range(680)) and specs.channel.notna().sum() == 600
    assert set(specs.pattern) == set(SHAPES) and specs.window.nunique() == 4 and set(specs.sign) == {-1, 1}
    direction_hash, spec_hash = sha(remember(ATLAS / 'directions.npz')), sha(ATLAS / 'case_specs.json')
    manifests, learning, costs, reference_orders = {}, [], [], {}
    for model, folder in FOLDERS.items():
        assert read_json(folder / 'status.json')['status'] == 'COMPLETED'
        manifest = read_json(folder / 'manifest.json'); manifests[model] = manifest
        assert not manifest['attack_data_used'] and not manifest['train4_used']
        if model == 'loo29':
            assert manifest['fit_examples'] == 393216 and manifest['target_names'] == targets
            for relative in ('results/relations/normal-data-2021/scaler.pkl',
                             'results/relations/normal-data-2021/manifest.json'):
                assert manifest['data_hashes'][relative] == INPUTS[relative]
            assert manifest['data_hashes']['results/observability/hai-cpu-v1/case_specs.json'] == spec_hash
            assert manifest['data_hashes']['results/observability/hai-cpu-v1/directions.npz'] == direction_hash
            costs.append(dict(model=model, parameters=manifest['nominal_parameters'],
                elapsed_seconds=manifest['elapsed_seconds'], inference_contract='contemporaneous linear predictor'))
            continue
        assert manifest['seed'] == 2021 and manifest['updates'] == 1152
        assert manifest['case_specs_sha256'] == spec_hash and manifest['directions_sha256'] == direction_hash
        assert read_json(folder / 'replay.json')['validation1_exact']
        history = read_json(folder / 'training.json')
        assert [row['epoch'] for row in history] == list(range(1, 13)) and history[-1]['updates'] == 1152
        require_finite(pd.DataFrame(history), ['training_loss', 'target_loss', 'contrastive_loss',
            'maximum_gradient_norm', 'validation1_mse', 'validation2_mse', 'validation_mse', 'epoch_seconds'])
        assert min(history, key=lambda row: row['validation_mse'])['epoch'] == manifest['best_epoch']
        learning.extend(dict(model=model, **row) for row in history)
        cost = read_json(folder / 'inference_cost.json')
        assert cost['input_window_equivalents_per_scored_window'] == 15
        costs.append(dict(model=model, parameters=manifest['parameters'], best_epoch=manifest['best_epoch'],
            fit_seconds=manifest['fit_seconds'], elapsed_seconds=manifest['elapsed_seconds'], **cost))
        if model in ARMS:
            assert manifest['parameters'] == 386735936
            assert manifest['target_exclusion_verified'] and manifest['evaluation_state_unchanged']
            exclusion = read_json(folder / 'target_exclusion.json')
            assert exclusion['actual_forward_exact'] and exclusion['targets'] == 15
            assert manifest['freeze_sha256'] == sha(remember(folder / 'FREEZE.json')) == sha(HERE / 'FREEZE.json')
            paths = [folder / 'training_windows.npy'] + [folder / f'epoch{epoch}_order.npz' for epoch in range(1, 13)]
            for path in paths:
                with_npz = path.suffix == '.npz'
                saved = array(path)
                values = {k: saved[k] for k in saved.files} if with_npz else {'windows': saved}
                if with_npz:
                    saved.close()
                for key, value in values.items():
                    identity = (path.name, key)
                    if model == '00':
                        reference_orders[identity] = value
                    else:
                        assert np.array_equal(value, reference_orders[identity]), f'{model}: unmatched training order'
    assert len({manifests[arm]['initial_state_sha256'] for arm in ARMS}) == 1
    assert all(row['initial_state_sha256'] == manifests['00']['initial_state_sha256'] for row in preflight)
    CHECKS.append(dict(check='paired_training_and_actual_target_exclusion', passed=True))
    return targets, scaler.scale_[:15], specs, learning, costs


def normals(targets, scales):
    normal, channels, pooled, saved_scores, thresholds = [], [], [], {}, {}
    for model, folder in FOLDERS.items():
        table = read_csv(folder / ('normal.csv' if model == 'loo29' else 'normal_scores.csv'))
        assert len(table) == 5 and not table.period.duplicated().any() and set(table.period) == set(PERIODS)
        require_finite(table, ['points', 'mean_score', 'normal_fpr', 'threshold'])
        old_channels = read_csv(folder / ('channel_metrics.csv' if model == 'loo29' else 'channel_mse.csv'))
        old_channels = old_channels.rename(columns={'normalized_mse': 'mse', 'normalized_mean_bias': 'bias'})
        assert len(old_channels) == 75 and not old_channels.duplicated(['period', 'target']).any()
        require_finite(old_channels, ['mse', 'bias'])
        threshold = float(read_json(folder / 'thresholds.json')['time']); thresholds[model] = threshold
        assert np.isfinite(threshold) and threshold > 0 and (table.threshold == threshold).all()
        saved_scores[model] = {}
        for period in PERIODS:
            points = 124928 if period == 'train3' else 32768
            error = array(folder / f'{period}_residuals.npy')
            expected_shape = (points, 15) if model == 'loo29' else (points // 2048, 2048, 15)
            assert error.shape == expected_shape and np.isfinite(error).all()
            error = error.astype(np.float64).reshape(-1, 2048, 15)
            name = f'{period}_scores.npy' if model == 'loo29' else f'{period}_time_scores.npy'
            score = array(folder / name)
            assert score.shape == (points,) and np.isfinite(score).all()
            assert np.array_equal(np.square(error.reshape(-1, 15)).mean(1), score), f'{model}/{period} score replay'
            saved_scores[model][period] = score
            means = error.mean(1, keepdims=True); bias = error.mean((0, 1))
            mse, dc = np.square(error).mean((0, 1)), np.square(means[:, 0]).mean(0)
            ac, between = np.square(error-means).mean((0, 1)), means[:, 0].var(0)
            close(f'{model}/{period}: DC+AC', mse, dc+ac)
            close(f'{model}/{period}: DC bias+variance', dc, np.square(bias)+between)
            old = old_channels[old_channels.period == period].set_index('target').loc[targets]
            close(f'{model}/{period}: saved channel MSE', mse, old.mse.to_numpy())
            close(f'{model}/{period}: saved channel bias', bias, old.bias.to_numpy())
            for j, target in enumerate(targets):
                channels.append(dict(model=model, period=period, target=target, points=points,
                    mse=float(mse[j]), dc_mse=float(dc[j]), ac_mse=float(ac[j]),
                    global_bias_squared=float(bias[j]**2), between_window_mean_variance=float(between[j]),
                    mean_residual=float(bias[j]), raw_rmse=float(np.sqrt(mse[j])*scales[j]),
                    raw_prediction_minus_observation_bias=float(-bias[j]*scales[j])))
            pooled.append(dict(model=model, period=period, points=points, mse=float(mse.mean()),
                dc_mse=float(dc.mean()), ac_mse=float(ac.mean()), global_bias_squared=float(np.square(bias).mean()),
                between_window_mean_variance=float(between.mean())))
            alarm = score > threshold; changes = np.diff(np.r_[False, alarm, False].astype(np.int8))
            lengths = np.flatnonzero(changes == -1)-np.flatnonzero(changes == 1)
            original = table[table.period == period].iloc[0]
            assert original.points == points
            close(f'{model}/{period}: saved normal metrics', np.array([score.mean(), alarm.mean()]),
                  np.array([original.mean_score, original.normal_fpr]))
            normal.append(dict(model=model, period=period, points=points, mse=float(score.mean()), threshold=threshold,
                normal_fpr=float(alarm.mean()), alarm_points=int(alarm.sum()), alarm_episodes=len(lengths),
                alarm_episodes_per_hour=len(lengths)*3600/points, longest_alarm_episode=int(lengths.max()) if len(lengths) else 0))
        assert threshold == float(np.quantile(np.r_[saved_scores[model]['calibration1'], saved_scores[model]['calibration2']], .99))
    return pd.DataFrame(normal), pd.DataFrame(channels), pd.DataFrame(pooled), saved_scores, thresholds


def synthetic(specs):
    frames, native_responses = [], {}
    for model, folder in FOLDERS.items():
        frame = read_csv(folder / 'cases.csv').sort_values('case_id').reset_index(drop=True)
        assert len(frame) == 680 and frame.case_id.is_unique and frame.case_id.tolist() == list(range(680))
        pd.testing.assert_frame_equal(frame[list(specs.columns)], specs, check_dtype=False)
        coordinate = frame.channel.notna()
        assert int(coordinate.sum()) == 600 and int((~coordinate).sum()) == 80
        for name in ('hit', 'target_hit1', 'target_hit3', 'joint_hit1'):
            allowed = frame[name].dropna().astype(str).str.lower()
            assert allowed.isin(['true', 'false', '1', '0']).all()
            frame[name] = frame[name].map(lambda v: np.nan if pd.isna(v) else float(str(v).lower() in ('true', '1')))
        require_finite(frame, ['coverage', 'preexisting_coverage', 'new_coverage', 'onset5_new_coverage', 'post132_new_coverage', 'hit'])
        for name in ('target_hit1', 'target_hit3', 'joint_hit1'):
            assert frame.loc[~coordinate, name].isna().all() and np.isfinite(frame.loc[coordinate, name]).all()
        long = frame.duration > 132
        assert frame.loc[~long, 'interior132_new_coverage'].isna().all()
        assert np.isfinite(frame.loc[long, 'interior132_new_coverage']).all()
        for name in CASE_METRICS:
            values = frame[name].dropna()
            assert values.between(0, 1).all(), name
        assert (frame.new_coverage <= frame.coverage).all()
        response = read_csv(folder / ('actual_response.csv' if model == 'loo29' else 'responses.csv'))
        assert len(response) == 680 and response.case_id.is_unique and set(response.case_id) == set(frame.case_id)
        native_responses[model] = response.assign(model=model)
        response = response.rename(columns={'event_response_energy_ratio': 'response_energy_ratio',
            'selected_target_response_energy_ratio': 'selected_target_response_ratio',
            'unperturbed_spillover_response_energy_ratio': 'other_targets_response_ratio'})
        frame = frame.merge(response[['case_id']+RESPONSE_METRICS], on='case_id', validate='one_to_one')
        if model == 'loo29':
            frame.loc[~coordinate, 'other_targets_response_ratio'] = np.nan  # No unique selected coordinate.
        require_finite(frame, ['response_energy_ratio'])
        assert np.isfinite(frame.loc[coordinate, ['selected_target_response_ratio', 'other_targets_response_ratio']]).all().all()
        assert frame.loc[~coordinate, ['selected_target_response_ratio', 'other_targets_response_ratio']].isna().all().all()
        assert np.isfinite(frame.loc[long, 'interior132_response_energy_ratio']).all()
        assert frame.loc[~long, 'interior132_response_energy_ratio'].isna().all()
        if model in ARMS:
            assert np.allclose(frame.loc[coordinate, 'selected_target_response_ratio'], 1, rtol=0, atol=5e-4)
        frame['model'], frame['case_type'] = model, np.where(coordinate, 'coordinate', 'coordinated')
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), native_responses


def aggregate(frame, keys):
    metrics = CASE_METRICS+RESPONSE_METRICS
    grouped = frame.groupby(keys, dropna=False, sort=False)
    means = grouped[metrics].mean()
    counts = grouped[metrics].count().add_suffix('_defined_cases')
    return means.join(counts).join(grouped.size().rename('cases')).reset_index()


def contrasts(frame, keys, metrics, probability=()):
    """Five conditional/interaction differences; probabilities are in pp."""
    rows = []
    selected = frame[frame.model.isin(ARMS)]
    for identity, group in selected.groupby(keys, dropna=False, sort=False):
        identity = identity if isinstance(identity, tuple) else (identity,)
        assert len(group) == 4 and set(group.model) == set(ARMS)
        values = group.set_index('model')
        for metric in metrics:
            raw = values.loc[list(ARMS), metric].to_numpy(dtype=float)
            assert np.isfinite(raw).all() or np.isnan(raw).all(), (identity, metric)
            a, b, c, d = raw; factor = 100 if metric in probability else 1
            row = dict(zip(keys, identity)) | dict(metric=metric, unit='percentage_points' if factor == 100 else 'original_metric_units')
            row.update({f'value_{arm}': float(value) for arm, value in zip(ARMS, raw)})
            row.update(identity_when_state0=(b-a)*factor, identity_when_state1=(d-c)*factor,
                state_when_identity0=(c-a)*factor, state_when_identity1=(d-b)*factor,
                interaction=(d-b-c+a)*factor)
            if metric in ('mse', 'dc_mse', 'ac_mse', 'global_bias_squared', 'between_window_mean_variance'):
                row['ratio11_to_00'] = float(d/a) if a > 0 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def decision(normal, by_shape):
    conditions = [dict(condition='integrity_and_target_exclusion', passed=True)]
    n = normal.set_index(['model', 'period'])
    s = by_shape[by_shape.case_type == 'coordinate'].set_index(['model', 'pattern'])
    def check(label, actual, operator, boundary, **context):
        passed = actual <= boundary if operator == '<=' else actual >= boundary
        conditions.append(dict(condition=label, actual=float(actual), operator=operator,
                               boundary=float(boundary), passed=bool(passed), **context))
    for period in TRANSFER:
        check('normal_fpr_at_most_2pct', n.loc[('11', period), 'normal_fpr'], '<=', .02, period=period)
        check('mse_at_most_90pct_new00', n.loc[('11', period), 'mse'], '<=', .9*n.loc[('00', period), 'mse'], period=period)
    for pattern in LONG:
        for metric in ('new_coverage', 'interior132_new_coverage'):
            check('gain_over_new00_at_least_20pp', s.loc[('11', pattern), metric]-s.loc[('00', pattern), metric],
                  '>=', .20, pattern=pattern, metric=metric, unit='fraction')
            check('deficit_to_loo_at_most_5pp', s.loc[('11', pattern), metric]-s.loc[('loo29', pattern), metric],
                  '>=', -.05, pattern=pattern, metric=metric, unit='fraction')
        check('post132_new_coverage_at_most_5pct', s.loc[('11', pattern), 'post132_new_coverage'], '<=', .05, pattern=pattern)
    for reference in ('00', 'loo29'):
        difference = np.mean([s.loc[('11', pattern), 'new_coverage']-s.loc[(reference, pattern), 'new_coverage'] for pattern in SHORT])
        check('short_shape_mean_loss_at_most_10pp', difference, '>=', -.10, reference=reference, patterns=list(SHORT), unit='fraction')
    passed = all(row['passed'] for row in conditions)
    return dict(candidate='11', passed=passed, decision='PASS_LIMITED_REPLICATION_ONLY' if passed else 'STOP_FIXED_PILOT_FAILED',
        conditions=conditions, coordinate_cases_per_model=600, coordinated_cases_reported_per_model=80,
        historical_path_and_dc_stop_decisions_unchanged=True, attack_evaluation_authorized=False,
        interpretation='Exploratory resource gate, not significance, causal proof, or deployment validation.')


def report(verdict, normal, by_shape):
    lines = ['# State × identity: frozen pilot results', '',
        f"Candidate **11**: **{verdict['decision']}**. All four cells and both external references are retained.", '',
        'The new 00 uses a shared learned query and differs from historical hidden-fixed. Identity is an explicit residual embedding; state is other-channel absolute window statistics.', '',
        '| Gate | Result |', '|---|---|']
    for row in verdict['conditions']:
        context = row.get('period', row.get('pattern', row.get('reference', '')))
        detail = '' if 'actual' not in row else f" ({row['actual']:.8g} {row['operator']} {row['boundary']:.8g})"
        lines.append(f"| {row['condition']} {context} {row.get('metric', '')} | {'PASS' if row['passed'] else 'FAIL'}{detail} |")
    lines += ['', '| Model | Period | MSE | Normal FPR |', '|---|---|---:|---:|']
    for row in normal[normal.period.isin(TRANSFER)].itertuples():
        lines.append(f'| {row.model} | {row.period} | {row.mse:.6g} | {row.normal_fpr:.3%} |')
    lines += ['', '| Model | Long shape | New coverage | Interior after 132 | Post-132 new alarms |', '|---|---|---:|---:|---:|']
    subset = by_shape[(by_shape.case_type == 'coordinate') & by_shape.pattern.isin(LONG)]
    for row in subset.itertuples():
        lines.append(f'| {row.model} | {row.pattern} | {row.new_coverage:.2%} | {row.interior132_new_coverage:.2%} | {row.post132_new_coverage:.2%} |')
    lines += ['', 'Full tables: `normal_all.csv`, `normal_channel_decomposition.csv`, `normal_pooled_decomposition.csv`,',
        '`synthetic_all_cases.csv`, `synthetic_by_shape.csv`, `synthetic_by_target.csv`, `synthetic_by_background.csv`,',
        '`synthetic_by_sign.csv`, `synthetic_by_target_background_sign.csv`, and `*_contrasts.csv`.', '',
        'Factor contrasts report identity at state-off/on, state at identity-off/on, and difference-in-differences. Probability differences use percentage points. A joint gain alone does not establish synergy.', '',
        'Coordinate cases: 600/model (120/shape); coordinated cases: 80/model (16/shape), with no unique-target truth. Every case, sign and background remains reported. Four shared backgrounds and one training seed do not provide independent-sample confidence intervals.', '',
        'DC/AC are defined over complete 2048-point windows. Raw-unit RMSE/bias are per target and never pooled across physical units. Bias uses observation minus prediction unless the column explicitly says otherwise.', '',
        'Neural inference uses 15 input-window equivalents per scored window and within-window future information. Cost and learning curves are in `costs.csv` and `learning_curves.csv`; an epoch-12 optimum is not proof of convergence.', '',
        'The old path/DC failures remain stopped. Passing this gate permits only limited replication after review; it does not establish superiority to the much smaller LOO29 or authorize attack/train4 evaluation. Fixed-threshold crossings, if produced, are descriptive and never a detector rescue.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write_json(OUT / 'status.json', dict(status='RUNNING'))
    try:
        targets, scales, specs, learning, costs = contracts()
        normal, channels, pooled, scores, thresholds = normals(targets, scales)
        cases, responses = synthetic(specs)
        tables = {'normal_all': normal, 'normal_channel_decomposition': channels, 'normal_pooled_decomposition': pooled,
            'synthetic_all_cases': cases, 'responses_all': cases[['model', 'case_id', 'case_type']+RESPONSE_METRICS],
            'learning_curves': pd.DataFrame(learning), 'costs': pd.DataFrame(costs)}
        tables.update({f'responses_source_{model}': frame for model, frame in responses.items()})
        for name, keys, subset in [
            ('synthetic_by_shape', ['model', 'case_type', 'pattern'], cases),
            ('synthetic_by_target', ['model', 'pattern', 'target'], cases[cases.case_type == 'coordinate']),
            ('synthetic_by_background', ['model', 'case_type', 'pattern', 'window'], cases),
            ('synthetic_by_sign', ['model', 'case_type', 'pattern', 'sign'], cases),
            ('synthetic_by_target_background_sign', ['model', 'case_type', 'pattern', 'direction', 'target', 'window', 'sign'], cases)]:
            tables[name] = aggregate(subset, keys)
        decomposition = ['mse', 'dc_mse', 'ac_mse', 'global_bias_squared', 'between_window_mean_variance']
        tables['normal_contrasts'] = contrasts(normal, ['period'], ['mse', 'normal_fpr', 'threshold'], ['normal_fpr'])
        tables['pooled_decomposition_contrasts'] = contrasts(pooled, ['period'], decomposition)
        tables['channel_decomposition_contrasts'] = contrasts(channels, ['period', 'target'], decomposition)
        tables['synthetic_shape_contrasts'] = contrasts(tables['synthetic_by_shape'], ['case_type', 'pattern'], CASE_METRICS, CASE_METRICS)
        tables['synthetic_case_contrasts'] = contrasts(cases, list(specs.columns), CASE_METRICS, CASE_METRICS)
        verdict = decision(normal, tables['synthetic_by_shape'])
        # One prespecified diagnosis, only when lower normal MSE coexists with a failed FPR gate.
        n = normal.set_index(['model', 'period'])
        diagnose = any(n.loc[('11', p), 'mse'] < n.loc[('00', p), 'mse'] and n.loc[('11', p), 'normal_fpr'] > .02 for p in TRANSFER)
        if diagnose:
            crossed = [dict(period=p, score_source=m, threshold_source=t, threshold=thresholds[t],
                points=len(scores[m][p]), alarm_points=int((scores[m][p] > thresholds[t]).sum()),
                descriptive_fpr=float((scores[m][p] > thresholds[t]).mean())) for p in PERIODS for m in ('00', '11') for t in ('00', '11')]
            tables['descriptive_score_threshold_cross'] = pd.DataFrame(crossed)
        write_json(OUT / 'threshold_diagnosis.json', dict(executed=bool(diagnose), threshold_updates=0,
            trigger='11 MSE below 00 and 11 FPR above 2% on any of validation1/2/train3', detector_rescue=False))
        for name, frame in tables.items():
            frame.to_csv(OUT / f'{name}.csv', index=False)
        write_json(OUT / 'decision.json', verdict)
        report(verdict, normal, tables['synthetic_by_shape'])
        write_json(OUT / 'checks.json', CHECKS)
        shutil.copyfile(Path(__file__), OUT / 'analyze.py')
        shutil.copyfile(HERE / 'FREEZE.json', OUT / 'FREEZE.json')
        for relative, digest in INPUTS.items():
            assert sha(ROOT / relative) == digest, f'Input changed during analysis: {relative}'
        products = {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'status.json'}
        write_json(OUT / 'manifest.json', dict(input_sha256=INPUTS, source_sha256=sha(Path(__file__)),
            artifact_sha256=products, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
            elapsed_seconds=time.perf_counter()-started, arms=ARMS, external_references=['historical-hidden-fixed', 'loo29'],
            target_names=targets, gate_candidate='11', normal_only=True, fixed_synthetic_atlas=True,
            new_model_fits=0, forward_calls=0, checkpoint_loaded=False, threshold_updates=0,
            attack_data_used=False, train4_used=False, historical_stop_decisions_unchanged=True))
        write_json(OUT / 'status.json', dict(status='COMPLETED', decision=verdict['decision']))
        print(json.dumps(dict(status='COMPLETED', decision=verdict['decision'], output=str(OUT))), flush=True)
    except Exception:
        write_json(OUT / 'input_hashes_partial.json', INPUTS)
        write_json(OUT / 'checks.json', CHECKS)
        write_json(OUT / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
