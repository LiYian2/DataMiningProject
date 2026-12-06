"""Frozen, CPU-only development/confirmation of a signed relation task."""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.special import gammaincc

from data import CONFIG, HERE, split, alter, known_score
from baselines import Baselines
from metrics import evaluate, summarize, gates_and_contrasts

ROOT = HERE.parents[1]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def array_sha(value):
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode()); digest.update(str(value.shape).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def table(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def verify_source():
    for name, digest in json.loads((HERE/'FREEZE.json').read_text())['sha256'].items():
        assert sha(ROOT/name) == digest, f'Frozen file changed: {name}'
    return sha(HERE/'FREEZE.json')


def execute(out, phase, development):
    began = time.perf_counter()
    frozen = verify_source()
    assert os.environ.get('OPENBLAS_NUM_THREADS') == str(CONFIG['threads'])
    assert os.environ.get('OMP_NUM_THREADS') == str(CONFIG['threads'])
    environment = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        sklearn=sklearn.__version__, interpreter=sys.executable, device='cpu', threads=CONFIG['threads'],
        phase=phase, source_freeze_sha256=frozen,
        source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip())
    write(out/'environment.json', environment)
    if phase == 'confirmation':
        if development is None:
            raise ValueError('Confirmation requires the completed development receipt')
        manifest = json.loads((development/'manifest.json').read_text())
        assert manifest['status'] == 'COMPLETED' and manifest['phase'] == 'development'
        assert manifest['source_freeze_sha256'] == frozen
        assert json.loads((development/'gates.json').read_text())['all_pass']
        for name, digest in manifest['output_sha256'].items():
            assert sha(development/name) == digest
        write(out/'confirmation_entrance.json', dict(development_manifest_sha256=sha(development/'manifest.json'),
            development_gates_pass=True, source_unchanged=True, confirmation_test_generated=False))

    reps = CONFIG['replicates'][phase]
    fits, thresholds, coefficients, calibration_diagnostic = [], [], [], []
    arrays, limits, calibrated = {}, {}, {}
    for rep in reps:
        for condition in CONFIG['conditions']:
            cell = f'{rep}-{condition}'
            tick = time.perf_counter()
            fit, calibration = (split(rep, role, condition) for role in ('fit', 'calibration'))
            for role, values in [('fit', fit), ('calibration', calibration)]:
                arrays[f'{cell}/{role}'] = array_sha(values)
            model = Baselines(fit, condition)
            model.save(out/f'model-{cell}.npz')
            values = model.score(calibration)
            calibrated[cell] = values
            limits[cell] = {method: float(np.quantile(score, .95, method='linear')) for method, score in values.items()}
            for method, score in values.items():
                thresholds.append(dict(replicate=rep, condition=condition, method=method,
                    threshold=limits[cell][method], calibration_windows=len(score),
                    calibration_fpr=float((score > limits[cell][method]).mean())))
            for row in model.coefficient_rows():
                coefficients.append(dict(replicate=rep, condition=condition, **row))
            fits.append(dict(replicate=rep, condition=condition, examples=len(fit),
                model_sha256=sha(out/f'model-{cell}.npz'), seconds=time.perf_counter()-tick))
            print(json.dumps(dict(stage='normal_fit_calibrate', cell=cell)), flush=True)
    # Complete and serialize every normal-only fit and threshold before any
    # test records in this phase are generated.
    table(out/'fits.csv', fits); table(out/'thresholds.csv', thresholds)
    table(out/'coefficients.csv', coefficients)
    write(out/'limits.json', limits)
    write(out/'test_entrance.json', dict(fits_completed=len(fits), expected_fits=6,
        thresholds_sha256=sha(out/'thresholds.csv'), test_generated=False,
        models={f"model-{r['replicate']}-{r['condition']}.npz": r['model_sha256'] for r in fits}))
    rows, construction = [], []
    for rep in reps:
        stationary_magnitude = None
        for condition in CONFIG['conditions']:
            cell = f'{rep}-{condition}'
            model = Baselines.load(out/f'model-{cell}.npz', condition)
            clean = split(rep, 'test', condition)
            magnitude = abs(np.fft.rfft(clean, axis=1))
            if condition == 'stationary':
                stationary_magnitude = magnitude
            else:
                np.testing.assert_allclose(magnitude, stationary_magnitude, rtol=0, atol=CONFIG['fft_magnitude_atol'])
            clean_scores = model.score(clean)
            saved = {f'calibration/{method}': values for method, values in calibrated[cell].items()}
            for family in CONFIG['families']:
                values = alter(clean, family)
                arrays[f'{cell}/{family}'] = array_sha(values)
                scores = clean_scores if family == 'clean' else model.score(values)
                error = float(np.max(np.abs(abs(np.fft.rfft(values, axis=1))-magnitude)))
                preserved = family != 'amplitude2'
                assert not preserved or error < CONFIG['fft_magnitude_atol']
                benign = family == 'clean' or family in CONFIG['benign_families']
                known_difference = float(np.max(abs(scores['known_relation']-clean_scores['known_relation'])))
                if benign:
                    assert known_difference < 1e-10
                construction.append(dict(replicate=rep, condition=condition, family=family,
                    spectrum_preserved=preserved, max_fft_magnitude_difference=error,
                    known_score_max_change=known_difference, input_change_rms=float(np.sqrt(np.square(values-clean).mean())),
                    known_score_mean=float(scores['known_relation'].mean())))
                for method, score in scores.items():
                    saved[f'{family}/{method}'] = score
                    rows.append(dict(replicate=rep, condition=condition, method=method, family=family,
                        **evaluate(clean_scores[method], score, limits[cell][method], family in CONFIG['anomalous_families'])))
            np.testing.assert_array_equal(saved['clean/channel_power'], saved['relation_flip/channel_power'])
            np.savez_compressed(out/f'scores-{cell}.npz', **saved)
            # Known relation: 48 iid exponential terms under the ideal normal law.
            normal_mean = 2*CONFIG['noise_sd']**2*CONFIG['length']/(2*48*(1+CONFIG['noise_sd']**2))
            calibration_diagnostic.append(dict(replicate=rep, condition=condition,
                threshold=limits[cell]['known_relation'], theoretical_shape=48, theoretical_mean=normal_mean,
                ideal_fpr=float(gammaincc(48, limits[cell]['known_relation']/(normal_mean/48)))))
            print(json.dumps(dict(stage='evaluate', cell=cell, examples=len(clean))), flush=True)
    table(out/'metrics.csv', rows); table(out/'summary.csv', summarize(rows))
    table(out/'construction.csv', construction)
    table(out/'calibration_diagnostic.csv', calibration_diagnostic)
    gates, contrasts = gates_and_contrasts(rows, reps)
    write(out/'gates.json', gates); table(out/'contrasts.csv', contrasts)
    write(out/'data_sha256.json', dict(description='dtype+shape+contiguous bytes; regenerate with the frozen generator', sha256=arrays))
    assert frozen == verify_source()
    for row in fits:
        assert sha(out/f"model-{row['replicate']}-{row['condition']}.npz") == row['model_sha256']
    products = {p.name: sha(p) for p in sorted(out.iterdir()) if p.name != 'status.json'}
    write(out/'manifest.json', dict(status='COMPLETED', **environment, seconds=time.perf_counter()-began,
        baseline_suites=len(fits), neural_fits=0, gpu_jobs=0, hpc_jobs=0, metric_rows=len(rows),
        gate_pass=gates['all_pass'], process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        output_sha256=products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=CONFIG['replicates'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--development', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    def timeout(signum, frame):
        raise TimeoutError('CPU phase wall-time budget exceeded; no automatic retry or GPU fallback')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(CONFIG['cpu_seconds_limit_per_phase'])
    write(args.out/'status.json', dict(status='RUNNING', phase=args.phase))
    try:
        execute(args.out.resolve(), args.phase, args.development.resolve() if args.development else None)
    except BaseException:
        write(args.out/'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise
    finally:
        signal.alarm(0)
    write(args.out/'status.json', dict(status='COMPLETED', phase=args.phase))
    print('COMPLETED', args.out)
