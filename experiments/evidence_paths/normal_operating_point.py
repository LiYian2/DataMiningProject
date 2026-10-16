"""Post-hoc normal operating points in original scale; no fits or new inference.

The float32 normal cache is inverse-scaled, not claimed to be a bitwise recovery
of the raw CSV. Saved residuals are observation minus prediction for both models.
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

ROOT = Path(__file__).resolve().parent.parents[1]
DATA = ROOT / 'results/relations/normal-data-2021'
SCREEN = ROOT / 'results/evidence_paths/dc-readout-normal-v1'
OUT = ROOT / 'results/evidence_paths/normal-operating-point-v1'
MODELS = {name: ROOT / f'results/evidence_paths/{folder}' for name, folder in
          [('loo29', 'path-ridge-v1'), ('reference2021', 'reference-2021-v1')]}
FIT_END, WIDTH = 196608, 2048
SPLITS = dict(fit=[0, FIT_END], validation=[198656, 231424], calibration=[233472, 266240])
PERIODS = {f'{role}{r}': (r, a, b) for role in ('validation', 'calibration')
           for r in (1, 2) for a, b in [SPLITS[role]]}
PERIODS['train3'] = (3, 0, 124928)
# Explicitly checked against HAI technical details v4.0, printed pages 12–13.
UNITS = dict(P1_FCV01Z='%', P1_FCV02Z='%', P1_FCV03Z='%',
    P1_FT01Z='l/h', P1_FT02Z='l/h', P1_FT03Z='l/h', P1_LCV01Z='%', P1_LIT01='mm',
    P1_PCV01Z='%', P1_PCV02Z='%', P1_PIT01='bar', P1_PIT02='bar',
    P1_TIT01='°C', P1_TIT02='°C', P1_TIT03='°C')
UNIT_SOURCE = dict(url='https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf',
    document='HAI Security Dataset technical details, version 4.0, May 2023', printed_pages=[12, 13],
    pdf_git_blob='18cb88514176e1c641f584cf24ac8e9559432b38',
    inspected_text_sha256='edc1582c73e13f0c51c395cf77920ff98d7ae76a24dc5a4742dd577ad791fbc1',
    units=UNITS, pcv02_description='Current position of the PCV02 valve', pcv02_change_unit='percentage points')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def distribution(values, period, targets):
    assert values.ndim == 2 and values.shape[1] == 15 and np.isfinite(values).all()
    quantiles = np.quantile(values, [0, .05, .5, .95, 1], axis=0)
    means, stds = values.mean(0), values.std(0, ddof=0)
    return [dict(period=period, target=target, points=len(values), unit=UNITS[target],
        minimum=float(quantiles[0, j]), q05=float(quantiles[1, j]), median=float(quantiles[2, j]),
        q95=float(quantiles[3, j]), maximum=float(quantiles[4, j]), mean=float(means[j]), std=float(stds[j]))
        for j, target in enumerate(targets)]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write(OUT / 'status.json', dict(status='RUNNING'))
    try:
        screen = json.loads((SCREEN / 'manifest.json').read_text())
        assert json.loads((SCREEN / 'status.json').read_text())['status'] == 'COMPLETED'
        assert sha(SCREEN / 'source_freeze.json') == screen['source_freeze_sha256']
        expected = json.loads((SCREEN / 'source_freeze.json').read_text())['input_and_source_sha256']
        paths = [DATA / name for name in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl')]
        paths += [DATA / f'train{r}_real.npy' for r in (1, 2, 3)]
        for folder in MODELS.values():
            paths += [folder / name for name in ('status.json', 'manifest.json')]
            paths += [folder / f'{period}_residuals.npy' for period in PERIODS]
        frozen = {str(path.relative_to(ROOT)): sha(path) for path in paths}
        for relative, digest in frozen.items():
            assert digest == expected[relative], f'Input differs from frozen DC screen: {relative}'
        shutil.copyfile(Path(__file__), OUT / 'normal_operating_point.py')
        write(OUT / 'input_freeze.json', dict(input_sha256=frozen,
            source_sha256=sha(Path(__file__)), screen_source_freeze_sha256=screen['source_freeze_sha256']))
        for folder in (DATA, *MODELS.values()):
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        data_manifest = json.loads((DATA / 'manifest.json').read_text())
        assert data_manifest['normal_only'] and not data_manifest['train4_used']
        assert data_manifest['splits'] == SPLITS and data_manifest['fit_points'] == 2 * FIT_END
        assert sha(DATA / 'scaler.pkl') == data_manifest['scaler_sha256']
        columns = json.loads((DATA / 'columns.json').read_text()); targets = columns['targets']
        assert len(targets) == 15 and set(targets) == set(UNITS) and targets == columns['all'][:15]
        with (DATA / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        assert scaler.n_features_in_ == 50 and list(scaler.feature_names_in_) == columns['all']
        assert int(scaler.n_samples_seen_) == 2 * FIT_END and scaler.with_mean and scaler.with_std
        mean, scale = scaler.mean_[:15], scaler.scale_[:15]
        assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
        real = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        assert len(real[3]) // WIDTH * WIDTH == PERIODS['train3'][2]
        fit = np.concatenate([real[r][:FIT_END, :15].astype(np.float64) for r in (1, 2)])
        inputs = distribution(fit * scale + mean, 'fit_pooled', targets); del fit
        biases = []
        for period, (r, a, b) in PERIODS.items():
            assert (b - a) % WIDTH == 0 and b <= len(real[r])
            observed = np.asarray(real[r][a:b, :15], dtype=np.float64) * scale + mean
            inputs.extend(distribution(observed, period, targets))
            for model, folder in MODELS.items():
                error = np.load(folder / f'{period}_residuals.npy')
                shape = (b - a, 15) if model == 'loo29' else ((b - a) // WIDTH, WIDTH, 15)
                assert error.shape == shape and np.isfinite(error).all()
                error = error.astype(np.float64).reshape(-1, 15) * scale
                residual_mean, rmse = error.mean(0), np.sqrt(np.square(error).mean(0))
                for j, target in enumerate(targets):
                    biases.append(dict(model=model, period=period, target=target, points=b-a, unit=UNITS[target],
                        error_unit='percentage points' if UNITS[target] == '%' else UNITS[target],
                        observation_mean_raw=float(observed[:, j].mean()),
                        prediction_mean_raw=float(observed[:, j].mean() - residual_mean[j]),
                        prediction_minus_observation_mean_raw=float(-residual_mean[j]),
                        observation_minus_prediction_mean_raw=float(residual_mean[j]), rmse_raw=float(rmse[j])))
        pd.DataFrame(inputs).to_csv(OUT / 'input_distributions.csv', index=False)
        pd.DataFrame(biases).to_csv(OUT / 'prediction_bias_rmse.csv', index=False)
        chosen = 'P1_PCV02Z'; j = targets.index(chosen)
        pcv = {row['period']: row for row in inputs if row['target'] == chosen}
        write(OUT / 'pcv02_operating_point.json', dict(target=chosen, selection='Preidentified by DC diagnosis; all15 targets retained.',
            description=UNIT_SOURCE['pcv02_description'], input_unit='%', change_unit='percentage points',
            distributions=pcv, train3_minus_fit_pooled={stat: pcv['train3'][stat] - pcv['fit_pooled'][stat]
                for stat in ('minimum', 'q05', 'median', 'q95', 'maximum', 'mean', 'std')},
            frozen_scaler_mean_raw=float(mean[j]), frozen_scaler_scale_raw=float(scale[j]),
            train3_mean_shift_in_frozen_fit_sd=float((pcv['train3']['mean'] - mean[j]) / scale[j]),
            model_errors=[row for row in biases if row['target'] == chosen]))
        write(OUT / 'unit_source.json', UNIT_SOURCE)
        for relative, digest in frozen.items():
            assert sha(ROOT / relative) == digest, f'Input changed during audit: {relative}'
        assert sha(Path(__file__)) == sha(OUT / 'normal_operating_point.py')
        assert sha(SCREEN / 'source_freeze.json') == screen['source_freeze_sha256']
        products = {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'status.json'}
        write(OUT / 'manifest.json', dict(input_sha256=frozen, source_sha256=sha(Path(__file__)), artifact_sha256=products,
            screen_source_freeze_sha256=sha(SCREEN / 'source_freeze.json'), python=sys.version, numpy=np.__version__,
            elapsed_seconds=time.perf_counter()-started, periods=PERIODS, fit_segments={str(r): [0, FIT_END] for r in (1, 2)},
            target_names=targets, residual_sign='observation minus prediction',
            bias_sign='prediction minus observation: positive means overprediction',
            residual_sign_sources=['path_ridge.py: residuals = x[:,:15] - predict(x)',
                'reference.py -> train_catch.residuals_for -> context/trained_mask.infer: residual = (x-output)[0,:, :15]'],
            inverse='raw = cached_float32.astype(float64) * fitted_scale + fitted_mean; raw residual = residual * fitted_scale',
            limitations='Float32 inverse-scale approximation to raw CSV; descriptive operating-point shift, not causal attribution or a detector change.',
            normal_only=True, raw_csv_read=False, train4_used=False, attack_data_used=False, training=False,
            new_model_fits=0, forward_calls=0, scaler_refit=False, threshold_updates=0))
        write(OUT / 'status.json', dict(status='COMPLETED'))
        print(json.dumps(dict(status='COMPLETED', output=str(OUT))), flush=True)
    except Exception:
        write(OUT / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
