"""Refit/replay a frozen phase; independently recompute score-based AP/counts."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np

from data import CONFIG, HERE, split, alter
from baselines import Baselines
from run import sha, array_sha, verify_source, write


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def independent_ap(clean, anomaly):
    value = np.r_[clean, anomaly]
    labels = np.r_[np.zeros(len(clean)), np.ones(len(anomaly))]
    order = np.argsort(-value, kind='stable')
    value, labels = value[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(value)), len(value)-1]
    tp = labels.cumsum()[ends]
    return float(np.sum(np.diff(np.r_[0, tp])*(tp/(ends+1)))/len(anomaly))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-12)


def audit(run, out):
    tick = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((run/'manifest.json').read_text())
    assert manifest['status'] == 'COMPLETED'
    assert verify_source() == manifest['source_freeze_sha256']
    assert manifest['neural_fits'] == manifest['gpu_jobs'] == manifest['hpc_jobs'] == 0
    for name, digest in manifest['output_sha256'].items():
        assert sha(run/name) == digest, name
    entrance = json.loads((run/'test_entrance.json').read_text())
    assert entrance['fits_completed'] == entrance['expected_fits'] == 6
    assert entrance['test_generated'] is False
    assert sha(run/'thresholds.csv') == entrance['thresholds_sha256']
    arrays = json.loads((run/'data_sha256.json').read_text())['sha256']
    limits = json.loads((run/'limits.json').read_text())
    metrics = read_csv(run/'metrics.csv')
    summaries = read_csv(run/'summary.csv')
    thresholds = read_csv(run/'thresholds.csv')
    assert (len(metrics), len(summaries), len(thresholds)) == (144, 48, 24)
    exact_data = exact_model = exact_scores = exact_thresholds = 0
    independently_checked_metrics = 0
    for rep in CONFIG['replicates'][manifest['phase']]:
        stationary_magnitude = None
        for condition in CONFIG['conditions']:
            cell = f'{rep}-{condition}'
            fit, calibration = (split(rep, role, condition) for role in ('fit', 'calibration'))
            for role, values in [('fit', fit), ('calibration', calibration)]:
                assert array_sha(values) == arrays[f'{cell}/{role}']
                exact_data += 1
            model = Baselines(fit, condition)
            stored = Baselines.load(run/f'model-{cell}.npz', condition)
            for key in model.state:
                np.testing.assert_array_equal(model.state[key], stored.state[key])
                exact_model += 1
            raw = np.load(run/f'scores-{cell}.npz')
            for method, values in model.score(calibration).items():
                np.testing.assert_array_equal(values, raw[f'calibration/{method}'])
                exact_scores += 1
                value = float(np.quantile(values, .95, method='linear'))
                assert value == limits[cell][method]
                row = next(r for r in thresholds if int(r['replicate']) == rep and r['condition'] == condition and r['method'] == method)
                assert float(row['threshold']) == value
                close(float(row['calibration_fpr']), np.mean(values > value))
                exact_thresholds += 1
            clean = split(rep, 'test', condition)
            magnitude = abs(np.fft.rfft(clean, axis=1))
            if condition == 'stationary':
                stationary_magnitude = magnitude
            else:
                np.testing.assert_allclose(magnitude, stationary_magnitude, rtol=0, atol=1e-10)
            for family in CONFIG['families']:
                x = alter(clean, family)
                assert array_sha(x) == arrays[f'{cell}/{family}']
                exact_data += 1
                if family != 'amplitude2':
                    np.testing.assert_allclose(abs(np.fft.rfft(x, axis=1)), magnitude, rtol=0, atol=1e-10)
                for method, values in model.score(x).items():
                    np.testing.assert_array_equal(values, raw[f'{family}/{method}'])
                    exact_scores += 1
                    baseline = raw[f'clean/{method}']
                    threshold = limits[cell][method]
                    after, before = values > threshold, baseline > threshold
                    row = next(r for r in metrics if int(r['replicate']) == rep and r['condition'] == condition and r['method'] == method and r['family'] == family)
                    assert int(row['examples']) == len(values) == 4096
                    assert float(row['threshold']) == threshold
                    assert int(row['alarm_count']) == int(after.sum())
                    assert int(row['clean_false_positives']) == int(before.sum())
                    assert int(row['newly_alarming_count']) == int((after & ~before).sum())
                    close(float(row['alarm_fraction']), np.mean(after))
                    close(float(row['clean_fpr']), np.mean(before))
                    close(float(row['newly_alarming_fraction']), np.mean(after & ~before))
                    close(float(row['paired_score_change']), np.mean(values-baseline))
                    if family in CONFIG['anomalous_families']:
                        close(float(row['ap']), independent_ap(baseline, values))
                    else:
                        assert row['ap'] == ''
                    independently_checked_metrics += 1
            np.testing.assert_array_equal(raw['clean/channel_power'], raw['relation_flip/channel_power'])
    for row in summaries:
        matched = [r for r in metrics if all(r[k] == row[k] for k in ('condition', 'method', 'family'))]
        assert len(matched) == 3
        for key in ('ap', 'alarm_fraction', 'clean_fpr', 'newly_alarming_fraction'):
            values = [float(r[key]) for r in matched if r[key] != '']
            if values:
                close(float(row[key+'_mean']), np.mean(values))
                close(float(row[key+'_sd']), np.std(values, ddof=1))
            else:
                assert row[key+'_mean'] == row[key+'_sd'] == ''
    # Replay gate implementation with numerically audited inputs, while the
    # primary score metrics above use independent AP and count calculations.
    from metrics import gates_and_contrasts
    numeric = []
    for row in metrics:
        numeric.append({**row, 'replicate': int(row['replicate']),
                        **{key: float(row[key]) if row[key] else None for key in ('ap', 'alarm_fraction', 'newly_alarming_fraction')}})
    gates, contrasts = gates_and_contrasts(numeric, CONFIG['replicates'][manifest['phase']])
    assert gates == json.loads((run/'gates.json').read_text())
    stored_contrasts = read_csv(run/'contrasts.csv')
    for first, second in zip(contrasts, stored_contrasts):
        for key, value in first.items(): close(value, float(second[key]))
    for name, digest in manifest['output_sha256'].items():
        assert sha(run/name) == digest, name
    receipt = dict(status='REPLAY_VERIFIED', phase=manifest['phase'], python=platform.python_version(), numpy=np.__version__,
        input_manifest_sha256=sha(run/'manifest.json'), frozen_sources=len(json.loads((HERE/'FREEZE.json').read_text())['sha256']),
        original_files_hash_verified=len(manifest['output_sha256']), exact_data_arrays=exact_data,
        baseline_refits=6, exact_parameter_arrays=exact_model, exact_score_arrays=exact_scores,
        exact_thresholds=exact_thresholds, independent_metric_rows=independently_checked_metrics,
        summary_rows_verified=len(summaries), scientific_gate_pass=gates['all_pass'],
        scientific_gates_passed=gates['passed'], scientific_gates_total=gates['total'], seconds=time.perf_counter()-tick,
        neural_fits=0, gpu_jobs=0, hpc_jobs=0,
        qualification='Same-environment automated replay, not independent human replication; no new scientific test draws.')
    write(out/'audit.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run.resolve(), args.out.resolve())
