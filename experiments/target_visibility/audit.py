"""Same-environment saved-output audit; never trains a neural model.

Rebuild data and classical fits, replay frozen checkpoints, and independently
compute evaluation metrics. Arrays/hashes/thresholds must match exactly;
independent scalar arithmetic allows only the declared rounding tolerance.
"""
import argparse
import json
import math
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from support import CONFIG, A2, a2_baselines, array_sha, sha, verify_source
from neural import N, build, predict, state_hash, per_channel_scores
from runtime import setup

SCALAR_RTOL = 1e-12
SCALAR_ATOL = 1e-14


def json_safe(value):
    """Retain failure details even when an audited value is non-finite."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    import csv
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def independent_ap(clean, altered):
    """Average precision with all tied scores admitted as one threshold group."""
    values = np.concatenate((clean, altered))
    labels = np.concatenate((np.zeros(len(clean), dtype=np.int64),
                             np.ones(len(altered), dtype=np.int64)))
    order = np.argsort(-values, kind='stable')
    ranked, truth = values[order], labels[order]
    last = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    cumulative_positive = np.cumsum(truth)[last]
    new_positive = np.diff(np.r_[0, cumulative_positive])
    precision = cumulative_positive / (last + 1)
    return math.fsum(float(n) * float(p) for n, p in zip(new_positive, precision)) / len(altered)


def independent_metrics(clean, candidate, threshold, anomalous):
    before = np.asarray(clean) > threshold
    after = np.asarray(candidate) > threshold
    n = len(candidate)
    count = int(np.count_nonzero(after))
    old_count = int(np.count_nonzero(before))
    new_count = int(np.count_nonzero(after & ~before))
    fraction = count / n
    z = 1.959963984540054
    denominator = 1 + z * z / n
    center = (fraction + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(fraction * (1 - fraction) / n + z * z / (4 * n * n)) / denominator
    return {
        'examples': n, 'anomalous': anomalous, 'threshold': threshold,
        'ap': independent_ap(clean, candidate) if anomalous else None,
        'alarm_count': count, 'alarm_fraction': fraction,
        'alarm_wilson95_lower': max(0.0, center - radius),
        'alarm_wilson95_upper': min(1.0, center + radius),
        'clean_false_positives': old_count, 'clean_fpr': old_count / n,
        'newly_alarming_count': new_count, 'newly_alarming_fraction': new_count / n,
        'paired_score_change': math.fsum(map(float, np.asarray(candidate) - np.asarray(clean))) / n,
    }


class Audit:
    def __init__(self):
        self.counts = defaultdict(int)
        self.failures = []

    def check(self, condition, label, detail=None):
        self.counts['checks'] += 1
        if not bool(condition):
            self.failures.append({'check': label, 'detail': detail})
        return bool(condition)

    def exact_array(self, actual, expected, label):
        a, b = np.asarray(actual), np.asarray(expected)
        okay = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
        detail = {'actual_shape': list(a.shape), 'expected_shape': list(b.shape),
                  'actual_dtype': str(a.dtype), 'expected_dtype': str(b.dtype)}
        if a.shape == b.shape and a.size:
            maximum = float(np.max(np.abs(a - b)))
            detail['max_absolute_difference'] = maximum if math.isfinite(maximum) else str(maximum)
        return self.check(okay, label, detail if not okay else None)

    def scalar(self, actual, text, label, exact=False):
        if actual is None:
            return self.check(text in ('', None), label, {'actual': None, 'saved': text})
        if isinstance(actual, (bool, np.bool_)):
            okay = str(text).lower() == str(bool(actual)).lower()
        elif isinstance(actual, (int, np.integer)):
            okay = float(text) == int(actual)
        else:
            value = float(text)
            okay = value == float(actual) if exact else math.isclose(
                value, float(actual), rel_tol=SCALAR_RTOL, abs_tol=SCALAR_ATOL)
        return self.check(okay, label, {'actual': actual, 'saved': text} if not okay else None)

    def require_clean(self, phase):
        if self.failures:
            raise RuntimeError(f'{phase} failed {len(self.failures)} checks; see audit.json')


def regenerated(rep, role, condition):
    return A2.make_normal(rep + N['split_offsets'][role], N['split_sizes'][role], condition).astype(np.float32)


def fit_statistics(fit):
    # Independent recomputation of the declared normal-fit float32 convention.
    return {'mean': fit.mean(axis=(0, 1), dtype=np.float32).tolist(),
            'stdev': np.sqrt(fit.var(axis=(0, 1), dtype=np.float32) + np.float32(1e-5)).tolist(),
            'windows': len(fit), 'origin': 'normal_fit_only', 'eps': 1e-5}


def score_forms(x, prediction, primary):
    channels = per_channel_scores(x, prediction)
    return {**primary, 'pair_joint': channels['joint'][:, :2].mean(1)}, channels


def keyed(rows, columns, audit, label):
    result = {}
    for row in rows:
        key = tuple(str(row[column]) for column in columns)
        audit.check(key not in result, f'{label}:unique:{key}')
        result[key] = row
    return result


def check_training_history(folder, training, audit):
    history = read_rows(folder / 'history.csv')
    audit.scalar(len(history), training['epochs'], f'{folder.name}:epochs')
    selected = min(history, key=lambda row: float(row['validation_mse']))
    audit.scalar(int(selected['epoch']), training['selected_epoch'], f'{folder.name}:selected_epoch')
    audit.scalar(float(selected['validation_mse']), training['validation_mse'],
                 f'{folder.name}:selected_mse', exact=True)
    significant = {'all4': float('inf'), 'pair01': float('inf')}
    stale = {'all4': 0, 'pair01': 0}
    for row in history:
        for name, column in [('all4', 'validation_mse'), ('pair01', 'validation_pair_mse')]:
            value = float(row[column])
            if value < significant[name] * (1 - N['significant_relative_improvement']):
                significant[name] = value
                stale[name] = 0
            else:
                stale[name] += 1
            audit.scalar(stale[name], row['stale_' + name], f'{folder.name}:{row["epoch"]}:stale_{name}')
    if training['stop_reason'] == 'dual_validation_plateau':
        audit.check(int(history[-1]['epoch']) >= N['min_epochs'] and
                    min(stale.values()) >= N['plateau_patience'], f'{folder.name}:declared_plateau')
    validated_updates = int(history[-1]['updates'])
    actual_updates = int(training['updates'])
    if training['stop_reason'] in ('wall_fit_limit', 'wall_total_limit'):
        # A cooperative wall stop can interrupt the next epoch before validation.
        maximum_unvalidated = math.ceil(N['split_sizes']['fit'] / N['batch_size'])
        audit.check(0 <= actual_updates - validated_updates <= maximum_unvalidated,
                    f'{folder.name}:bounded_unvalidated_updates',
                    {'validated': validated_updates, 'actual': actual_updates,
                     'maximum_unvalidated': maximum_unvalidated})
    else:
        audit.scalar(validated_updates, actual_updates, f'{folder.name}:updates')
    return selected


def execute(run, audit):
    manifest = read_json(run / 'manifest.json')
    audit.check(manifest.get('status') == 'COMPLETED', 'manifest:completed')
    audit.check(read_json(run / 'status.json').get('status') == 'COMPLETED', 'status:completed')
    for relative, digest in manifest['output_sha256'].items():
        path = (run / relative).resolve()
        safe = path.is_relative_to(run) and path.is_file()
        audit.check(safe, f'manifest:path:{relative}')
        if safe:
            audit.check(sha(path) == digest, f'manifest:hash:{relative}')
            audit.counts['original_file_hashes'] += 1
    frozen = verify_source('neural')
    audit.check(frozen == manifest['source_freeze_sha256'], 'source_freeze:matches_run')
    audit.require_clean('Original artifacts/source')
    environment = setup()
    saved_environment = read_json(run / 'environment.json')
    for key in ('python', 'torch', 'numpy', 'device', 'cuda_runtime', 'gpu_name', 'threads',
                'deterministic_algorithms', 'tf32', 'mixed_precision', 'cublas_workspace_config'):
        audit.check(environment[key] == saved_environment[key], 'environment:' + key,
                    {'current': environment[key], 'saved': saved_environment[key]})
    audit.require_clean('Replay numerical environment')
    training = read_rows(run / 'training.csv')
    fitted = keyed(training, ['replicate', 'condition', 'arm'], audit, 'training')
    saved_hashes = read_json(run / 'data_prediction_sha256.json')
    saved_statistics = read_json(run / 'fit_statistics.json')
    limits = read_json(run / 'limits.json')
    threshold_table = keyed(read_rows(run / 'thresholds.csv'),
                            ['replicate', 'condition', 'method', 'form'], audit, 'thresholds')
    metric_columns = ['replicate', 'condition', 'method', 'form', 'family']
    metric_table = keyed(read_rows(run / 'metrics.csv'), metric_columns, audit, 'metrics')
    channel_table = keyed(read_rows(run / 'channel_diagnostics.csv'),
                          ['replicate', 'condition', 'arm', 'family', 'channel'], audit, 'channels')
    invariant_table = keyed(read_rows(run / 'target_invariance.csv'),
                            ['replicate', 'condition', 'arm', 'target'], audit, 'invariance')
    diagnostic_table = keyed(read_rows(run / 'diagnostics.csv'),
                             ['replicate', 'condition', 'arm'], audit, 'diagnostics')
    entrance = read_json(run / 'test_entrance.json')
    audit.check(entrance['test_generated'] is False, 'test_barrier:recorded_before_test')
    audit.scalar(len(training), entrance['fits_completed'], 'test_barrier:fit_count')
    audit.check(sha(run / 'thresholds.csv') == entrance['threshold_sha256'], 'test_barrier:threshold_hash')
    for relative, digest in entrance['checkpoints'].items():
        audit.check(sha(run / relative) == digest, 'test_barrier:checkpoint:' + relative)
    Baselines = a2_baselines()
    expected_hashes = set()
    recomputed_metrics = []
    checked_threshold_keys, checked_metric_keys = set(), set()
    for rep in N['replicates']:
        for condition in N['conditions']:
            cell = f'{rep}-{condition}'
            datasets = {role: regenerated(rep, role, condition) for role in
                        ('fit', 'validation', 'calibration', 'test')}
            clean = datasets['test']
            cases = {family: A2.alter(clean.astype(float), family).astype(np.float32)
                     for family in A2.CONFIG['families']}
            for role, array in [*(item for item in datasets.items() if item[0] != 'test'), *cases.items()]:
                key = f'{cell}/{role}'
                expected_hashes.add(key)
                audit.check(array_sha(array) == saved_hashes.get(key), 'data:' + key)
                audit.counts['regenerated_arrays'] += 1
            stats = fit_statistics(datasets['fit'])
            audit.check(stats == saved_statistics[cell], 'fit_statistics:' + cell)
            baseline = Baselines(datasets['fit'].astype(float), condition)
            with np.load(run / f'baseline-{cell}.npz') as saved_baseline:
                audit.check(set(saved_baseline.files) == set(baseline.state), 'baseline:keys:' + cell)
                for name, array in baseline.state.items():
                    audit.exact_array(array, saved_baseline[name], f'baseline:{cell}/{name}')
                    audit.counts['classical_parameter_arrays'] += 1
            all_scores = {'calibration': {method: {'score': score} for method, score in
                                         baseline.score(datasets['calibration'].astype(float)).items()}}
            for family, values in cases.items():
                all_scores[family] = {method: {'score': score} for method, score in
                                     baseline.score(values.astype(float)).items()}
            for arm in N['arms']:
                key = (str(rep), condition, arm)
                if key not in fitted:
                    continue  # A deferred fit remains deferred; no replacement is trained.
                row = fitted[key]
                folder = run / f'fit-{cell}-{arm}'
                audit.check(sha(folder / 'checkpoint.pt') == row['checkpoint_sha256'], f'checkpoint:{cell}/{arm}')
                selected = check_training_history(folder, row, audit)
                model = build(arm, rep, stats)
                audit.check(state_hash(model) == row['initial_state_sha256'], f'initial_state:{cell}/{arm}')
                model.load_state_dict(torch.load(folder / 'checkpoint.pt', weights_only=True))
                audit.exact_array(model.fit_mean.detach().cpu().numpy(),
                                  np.array(stats['mean'], dtype=np.float32), f'checkpoint_fit_mean:{cell}/{arm}')
                audit.exact_array(model.fit_stdev.detach().cpu().numpy(),
                                  np.array(stats['stdev'], dtype=np.float32), f'checkpoint_fit_sd:{cell}/{arm}')
                before = state_hash(model)
                val_prediction, val_forms = predict(model, datasets['validation'], rep + 500000)
                val_error = (val_prediction - datasets['validation']).astype(float)
                audit.scalar(float(val_forms['time'].mean()), row['validation_mse'], f'validation:{cell}/{arm}', exact=True)
                audit.scalar(float(np.square(val_error[:, :, :2]).mean()), selected['validation_pair_mse'],
                             f'validation_pair:{cell}/{arm}', exact=True)
                for j, value in enumerate(np.square(val_error).mean((0, 1))):
                    audit.scalar(float(value), selected[f'validation_channel{j}_mse'], f'validation_channel:{cell}/{arm}/{j}', exact=True)
                audit.counts['checkpoint_validation_replays'] += 1
                anchor = None
                for family, values in [('calibration', datasets['calibration']), *cases.items()]:
                    prediction, primary = predict(model, values, rep + 500000)
                    forms, channels = score_forms(values, prediction, primary)
                    all_scores[family][arm] = forms
                    hkey = f'{cell}/{family}/{arm}/prediction'
                    expected_hashes.add(hkey)
                    audit.check(array_sha(prediction) == saved_hashes.get(hkey), 'prediction:' + hkey)
                    audit.counts['prediction_hashes'] += 1
                    if family == 'calibration':
                        continue
                    for j in range(4):
                        saved_channel = channel_table[(str(rep), condition, arm, family, str(j))]
                        for name, form in [('mse', 'time'), ('frequency', 'frequency'), ('joint', 'joint')]:
                            audit.scalar(float(channels[form][:, j].mean()), saved_channel[name],
                                         f'channel:{cell}/{arm}/{family}/{j}/{name}')
                        audit.counts['channel_rows'] += 1
                    if family == 'clean':
                        anchor = prediction
                    if family == 'relation_flip':
                        dx, dp = (values - clean).astype(float), (prediction - anchor).astype(float)
                        norm2 = np.square(dx).sum((1, 2))
                        diagnostic = {
                            'prediction_follow_gain': float(((dx * dp).sum((1, 2)) / norm2).mean()),
                            'residual_response_ratio': float(np.sqrt(np.square(dx - dp).sum((1, 2)) / norm2).mean()),
                            'changed_target_prediction_max_difference': float(np.max(abs(prediction[:, :, 1] - anchor[:, :, 1]))),
                        }
                        saved_diagnostic = diagnostic_table[key]
                        for name, value in diagnostic.items():
                            audit.scalar(value, saved_diagnostic[name], f'diagnostic:{cell}/{arm}/{name}')
                        audit.counts['response_diagnostic_rows'] += 1
                # Actual trained own-target replacement; not inferred from detach/autograd.
                for j in range(4):
                    probe = clean[:32].copy()
                    probe[:, :, j] = 3 * probe[::-1, :, j] + 7
                    original, _ = predict(model, clean[:32], rep + 500000)
                    changed, _ = predict(model, probe, rep + 500000)
                    error = float(np.max(abs(original[:, :, j] - changed[:, :, j])))
                    recorded = invariant_table[(str(rep), condition, arm, str(j))]
                    audit.scalar(error, recorded['max_prediction_difference'], f'invariance_value:{cell}/{arm}/{j}', exact=True)
                    audit.scalar(error == 0, recorded['own_target_invariant'], f'invariance_flag:{cell}/{arm}/{j}')
                    if arm == 'hidden_fixed':
                        audit.check(error == 0, f'hidden_actual_invariance:{cell}/{j}')
                        audit.counts['hidden_actual_invariance_replays'] += 1
                    audit.counts['invariance_rows'] += 1
                audit.check(before == state_hash(model), f'evaluation_state_unchanged:{cell}/{arm}')
                del model
            with np.load(run / f'scores-{cell}.npz') as saved_scores:
                expected_score_keys = set()
                for family, methods in all_scores.items():
                    for method, forms in methods.items():
                        for form, values in forms.items():
                            array_key = f'{family}/{method}/{form}'
                            expected_score_keys.add(array_key)
                            audit.exact_array(values, saved_scores[array_key], 'score:' + cell + '/' + array_key)
                            audit.counts['score_arrays'] += 1
                            if family == 'calibration':
                                threshold = float(np.quantile(values, .95, method='linear'))
                                audit.scalar(threshold, limits[cell][method][form], f'limit:{cell}/{method}/{form}', exact=True)
                                tkey = (str(rep), condition, method, form)
                                checked_threshold_keys.add(tkey)
                                saved_threshold = threshold_table[tkey]
                                for name, actual in [('threshold', threshold), ('calibration_windows', len(values)),
                                                     ('calibration_fpr', float((values > threshold).mean()))]:
                                    audit.scalar(actual, saved_threshold[name], f'threshold:{cell}/{method}/{form}/{name}', exact=True)
                                audit.counts['thresholds'] += 1
                            else:
                                threshold = limits[cell][method][form]
                                calculated = independent_metrics(all_scores['clean'][method][form], values,
                                                                 threshold, family in A2.CONFIG['anomalous_families'])
                                mkey = (str(rep), condition, method, form, family)
                                checked_metric_keys.add(mkey)
                                recorded = metric_table[mkey]
                                for name, value in calculated.items():
                                    audit.scalar(value, recorded[name], f'metric:{cell}/{method}/{form}/{family}/{name}')
                                recomputed_metrics.append(dict(replicate=rep, condition=condition, method=method,
                                                               form=form, family=family, **calculated))
                                audit.counts['independent_metric_rows'] += 1
                audit.check(expected_score_keys == set(saved_scores.files), 'score_key_coverage:' + cell)
            print(f'AUDITED {cell}', flush=True)
    audit.check(set(saved_hashes) == expected_hashes, 'data_prediction_hash_key_coverage')
    audit.check(set(threshold_table) == checked_threshold_keys, 'threshold_row_coverage')
    audit.check(set(metric_table) == checked_metric_keys, 'metric_row_coverage')
    audit.check(len(channel_table) == audit.counts['channel_rows'], 'channel_row_coverage')
    audit.check(len(invariant_table) == audit.counts['invariance_rows'], 'invariance_row_coverage')
    audit.check(len(diagnostic_table) == audit.counts['response_diagnostic_rows'], 'diagnostic_row_coverage')
    groups = defaultdict(list)
    group_columns = ['condition', 'method', 'form', 'family']
    for row in recomputed_metrics:
        groups[tuple(row[key] for key in group_columns)].append(row)
    summaries = keyed(read_rows(run / 'summary.csv'), group_columns, audit, 'summary')
    audit.check(set(summaries) == set(groups), 'summary_row_coverage')
    for key, rows in groups.items():
        saved = summaries[key]
        audit.scalar(len(rows), saved['replicates'], f'summary:{key}:replicates')
        for name in ('ap', 'alarm_fraction', 'clean_fpr', 'newly_alarming_fraction'):
            values = [float(row[name]) for row in rows if row[name] is not None]
            mean = math.fsum(values) / len(values) if values else None
            sd = math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else None
            audit.scalar(mean, saved[name + '_mean'], f'summary:{key}:{name}:mean')
            audit.scalar(sd, saved[name + '_sd'], f'summary:{key}:{name}:sd')
        audit.counts['independent_summary_rows'] += 1
    adequacy = read_json(run / 'training_adequacy.json')
    audit.scalar(len(training), adequacy['fits_completed'], 'adequacy:fits_completed')
    audit.scalar(sum(row['stop_reason'] == 'dual_validation_plateau' for row in training),
                 adequacy['plateau_fits'], 'adequacy:plateau_fits')
    audit.check(verify_source('neural') == frozen, 'source_freeze:unchanged_after_audit')
    return environment, adequacy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run):
        raise ValueError('audit output must be outside the immutable run directory')
    out.mkdir(parents=True, exist_ok=False)
    audit = Audit()
    result = {'status': 'RUNNING', 'scope': 'Same-environment checkpoint inference replay and independent metric arithmetic; no neural retraining or independent human replication.',
              'run': str(run), 'new_neural_fits': 0, 'gpu_inference_used': False,
              'array_comparison': 'exact dtype/shape/values and hashes',
              'scalar_comparison': {'rtol': SCALAR_RTOL, 'atol': SCALAR_ATOL},
              'does_not_certify_scientific_gate_pass': True}
    failure = None
    try:
        result['environment'], result['training_adequacy'] = execute(run, audit)
        result['status'] = 'REPLAY_VERIFIED' if not audit.failures else 'FAILED'
    except BaseException:
        failure = traceback.format_exc()
        result['status'] = 'FAILED'
        result['exception'] = failure
    result.update(counts=dict(audit.counts), failures=audit.failures)
    result['gpu_inference_used'] = audit.counts['checkpoint_validation_replays'] > 0 or audit.counts['prediction_hashes'] > 0
    (out / 'audit.json').write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'counts': result['counts'],
                      'failures': len(audit.failures), 'exception': failure}), flush=True)
    if result['status'] != 'REPLAY_VERIFIED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
