"""Replay the frozen CPU pilot, without training or modifying its evidence.

Average precision is independently computed at tied-score block boundaries.
The other replay checks reuse the declared generator and inference code; this
is automated reproducibility, not an independent research replication.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaincc

from data import CONFIG, HERE, split, alter, known_score
from backbone import build, predict
from baselines import Baselines


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def ap(clean, candidate):
    scores = np.r_[clean, candidate]
    labels = np.r_[np.zeros(len(clean)), np.ones(len(candidate))]
    order = np.argsort(-scores, kind='stable')
    labels, scores = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(scores)-1]
    tp = labels.cumsum()[ends]
    increments = np.diff(np.r_[0, tp])
    return float(np.sum(increments * tp / (ends+1)) / len(candidate))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def audit(run, out):
    out.mkdir(parents=True, exist_ok=False)
    root = HERE.parents[1]
    manifest = json.loads((run/'manifest.json').read_text())
    assert manifest['status'] == 'COMPLETED'
    assert manifest['gpu_jobs'] == manifest['hpc_jobs'] == 0
    assert sha(HERE/'FREEZE.json') == manifest['source_freeze_sha256']
    source = json.loads((HERE/'FREEZE.json').read_text())['sha256']
    for name, digest in source.items():
        assert sha(root/name) == digest, name
    for name, digest in manifest['output_sha256'].items():
        assert sha(run/name) == digest, name

    torch.set_num_threads(CONFIG['threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    training = read_csv(run/'training.csv')
    rows = read_csv(run/'metrics.csv')
    limits = read_csv(run/'thresholds.csv')
    summaries = read_csv(run/'summary.csv')
    contrasts = read_csv(run/'contrasts.csv')
    assert (len(training), len(rows), len(limits), len(summaries), len(contrasts)) == (18, 594, 66, 198, 30)
    assert len(read_csv(run/'construction.csv')) == 27
    assert len(read_csv(run/'diagnostics.csv')) == 162
    entrance = json.loads((run/'test_entrance.json').read_text())
    assert entrance['all_fits_completed'] == entrance['expected_fits'] == 18
    assert entrance['test_records_generated'] is False
    curves, calibration_diagnostic = [], []
    exact_scores = exact_thresholds = regenerated = power_checks = 0
    max_power_error = 0.0
    for replicate in CONFIG['replicates']:
        paired = [row for row in training if int(row['replicate']) == replicate]
        assert len({row['initial_state_sha256'] for row in paired}) == 1
        assert len({row['training_order_sha256'] for row in paired}) == 1
        assert all(int(row['updates']) == 100 and row['device'] == 'cpu' for row in paired)
        for row in paired:
            folder = run/f"fit-{replicate}-{row['arm']}"
            assert sha(folder/'checkpoint.pt') == row['checkpoint_sha256']
            history = read_csv(folder/'history.csv')
            assert len(history) == 10
            assert min(history, key=lambda v: float(v['validation_mse']))['epoch'] == row['selected_epoch']
            curves.extend(history)
        normal = np.load(run/f'normal-{replicate}.npz')
        for role in ('fit', 'validation', 'calibration'):
            np.testing.assert_array_equal(normal[role], split(replicate, role))
            regenerated += 1
        test = np.load(run/f'test-{replicate}.npz')
        clean = split(replicate, 'test')
        np.testing.assert_array_equal(test['clean'], clean)
        regenerated += 1
        clean_magnitude = np.abs(np.fft.rfft(clean.astype(float), axis=1))
        for family in CONFIG['families']:
            np.testing.assert_array_equal(test[family], alter(clean, family))
            regenerated += 1
            if family != 'amplitude2':
                error = float(np.abs(np.abs(np.fft.rfft(test[family].astype(float), axis=1))-clean_magnitude).max())
                max_power_error = max(max_power_error, error)
                assert error < 1e-5
                power_checks += 1
        for family in CONFIG['benign_families']:
            np.testing.assert_allclose(known_score(test[family]), known_score(clean), rtol=1e-6, atol=1e-7)
        scores = np.load(run/f'scores-{replicate}.npz')
        declared = json.loads((run/f'thresholds-{replicate}.json').read_text())
        assert declared['test_generated'] is False
        classical = Baselines(normal['fit'])
        calibrations = {method: {'score': values} for method, values in classical.score(normal['calibration']).items()}
        for family in test.files:
            for method, values in classical.score(test[family]).items():
                np.testing.assert_array_equal(values, scores[f'{method}/score/{family}'])
                exact_scores += 1
        for arm in CONFIG['arms']:
            model = build(arm, replicate)
            model.load_state_dict(torch.load(run/f'fit-{replicate}-{arm}/checkpoint.pt', weights_only=True))
            _, calibrations[arm], _ = predict(model, normal['calibration'], replicate+500000)
            for family in test.files:
                _, forms, _ = predict(model, test[family], replicate+500000)
                for form, values in forms.items():
                    np.testing.assert_array_equal(values, scores[f'{arm}/{form}/{family}'])
                    exact_scores += 1
        for row in (r for r in limits if int(r['replicate']) == replicate):
            values = calibrations[row['method']][row['form']]
            threshold = np.quantile(values, .95, method='linear')
            assert float(threshold) == float(row['threshold']) == declared['limits'][row['method']][row['form']]
            close((values > threshold).mean(), float(row['calibration_fpr']))
            exact_thresholds += 1
        for row in (r for r in rows if int(r['replicate']) == replicate):
            method, form, family = row['method'], row['form'], row['family']
            before = scores[f'{method}/{form}/clean']
            after = scores[f'{method}/{form}/{family}']
            threshold = declared['limits'][method][form]
            assert float(row['threshold']) == threshold
            close(float(row['clean_fpr']), np.mean(before > threshold))
            close(float(row['alarm_fraction']), np.mean(after > threshold))
            close(float(row['newly_alarming_fraction']), np.mean((after > threshold) & (before <= threshold)))
            close(float(row['paired_score_change_mean']), np.mean(after-before))
            assert int(row['examples']) == len(after) == 256
            assert int(row['clean_false_positives']) == int((before > threshold).sum())
            if row['anomalous'] == 'True':
                close(float(row['ap']), ap(before, after))
                assert int(row['detected']) == int((after > threshold).sum())
            else:
                assert row['ap'] == row['detected'] == ''
        # Analytic diagnostic, no new draws or threshold changes. In exact
        # arithmetic, 6*24 independent squared complex noise differences are
        # exponential; their average is Gamma(shape=144, scale=mean/144).
        shape = 6 * 24
        normal_mean = 2 * CONFIG['noise_sd']**2 * CONFIG['length'] / (2*48*(1+CONFIG['noise_sd']**2))
        threshold = declared['limits']['known_relation']['score']
        clean_score = scores['known_relation/score/clean']
        calibration_diagnostic.append(dict(replicate=replicate, threshold=threshold,
            theoretical_shape=shape, theoretical_mean=normal_mean,
            ideal_distribution_fpr=float(gammaincc(shape, threshold/(normal_mean/shape))),
            observed_clean_fpr=float((clean_score > threshold).mean()),
            observed_clean_false_positives=int((clean_score > threshold).sum()), examples=len(clean_score)))

    index = {(int(r['replicate']), r['method'], r['form'], r['family']): r for r in rows}
    for row in summaries:
        matched = [index[(rep, row['method'], row['form'], row['family'])] for rep in CONFIG['replicates']]
        for key in ('ap', 'clean_fpr', 'alarm_fraction', 'newly_alarming_fraction'):
            values = [float(r[key]) for r in matched if r[key] != '']
            if values:
                close(float(row[key+'_mean']), np.mean(values))
                close(float(row[key+'_sd']), np.std(values, ddof=1))
            else:
                assert row[key+'_mean'] == row[key+'_sd'] == ''
    for row in contrasts:
        key = (int(row['replicate']), 'frequency', 'joint', row['family'])
        candidate = index[key]
        control = index[(key[0], row['contrast'].removeprefix('frequency-minus-'), key[2], key[3])]
        for metric, difference in [('ap', 'ap_difference'), ('alarm_fraction', 'recall_difference'), ('clean_fpr', 'fpr_difference')]:
            close(float(row[difference]), float(candidate[metric])-float(control[metric]))
    gates = {}
    for rep in CONFIG['replicates']:
        for family in CONFIG['primary_families']:
            gates[f'{rep}/{family}/known_recall_ge95pct'] = float(index[(rep, 'known_relation', 'score', family)]['alarm_fraction']) >= .95
        for family in ('clean', *CONFIG['benign_families']):
            gates[f'{rep}/{family}/known_fpr_le8pct'] = float(index[(rep, 'known_relation', 'score', family)]['alarm_fraction']) <= .08
    recorded = json.loads((run/'construction_gates.json').read_text())
    assert recorded['conditions'] == gates
    assert recorded['all_pass'] == all(gates.values())
    for name, digest in manifest['output_sha256'].items():
        assert sha(run/name) == digest, name
    for filename, values in [('training_curves.csv', curves), ('calibration_diagnostic.csv', calibration_diagnostic)]:
        with (out/filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=values[0].keys(), lineterminator='\n')
            writer.writeheader(); writer.writerows(values)
    receipt = dict(status='REPLAY_VERIFIED', python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        input_manifest_sha256=sha(run/'manifest.json'), frozen_source_files_verified=len(source),
        output_files_hash_verified=len(manifest['output_sha256']), regenerated_data_arrays=regenerated,
        exact_score_arrays=exact_scores, exact_thresholds=exact_thresholds, independently_recomputed_metric_rows=len(rows),
        summary_rows_verified=len(summaries), paired_contrast_rows_verified=len(contrasts),
        phase_power_checks=power_checks, max_fft_magnitude_difference=max_power_error,
        scientific_gate_passed=recorded['all_pass'], scientific_conditions_passed=sum(gates.values()),
        scientific_conditions_total=len(gates), new_fits=0, gpu_jobs=0, hpc_jobs=0,
        qualification='Automated same-environment replay; scientific gate failure retained. Not independent replication.')
    (out/'audit.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run.resolve(), args.out.resolve())
