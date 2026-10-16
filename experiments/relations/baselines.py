"""PCA and Isolation Forest on the same normal fit/calibration as the context study."""
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from common import ROOT, DATA, SPLITS, WIDTH, load_arrays, period_segments, sha, write_json
from train_catch import energies

HERE = Path(__file__).parent
OUT = ROOT / 'results/relations/baselines-2021'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('baselines.py', 'PROTOCOL.md', 'common.py'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        real, _ = load_arrays()
        fit = np.concatenate([real[r][:SPLITS['fit'][1], :15] for r in (1, 2)])
        started = time.perf_counter()
        pca = PCA(n_components=.95, svd_solver='full').fit(fit)
        pca_seconds = time.perf_counter() - started
        started = time.perf_counter()
        forest = IsolationForest(n_estimators=100, max_samples=256,
                                 random_state=2021, n_jobs=4).fit(fit)
        if_seconds = time.perf_counter() - started
        with (OUT / 'models.pkl').open('wb') as stream:
            pickle.dump({'pca': pca, 'if': forest}, stream)
        residuals, scores = {}, {}
        for role, record, a, b in period_segments(real):
            target = np.array(real[record][a:b, :15], order='C')
            error = target - pca.inverse_transform(pca.transform(target))
            error = np.ascontiguousarray(error, dtype=np.float32)
            residuals[role] = error
            np.save(OUT / f'pca_{role}_residuals.npy', error)
            scores[role] = {f'pca-{form}': energy.mean(1) for form, energy in energies(error).items()}
            scores[role]['if'] = -forest.score_samples(target)
        limits = {model: float(np.quantile(np.r_[scores['calibration1'][model],
                                                scores['calibration2'][model]], .99))
                  for model in scores['calibration1']}
        rows = []
        for role, models in scores.items():
            for model, score in models.items():
                np.save(OUT / f'{model}_{role}_scores.npy', score)
                alarm = score > limits[model]
                rows.append({'model': model, 'period': role, 'points': len(score),
                             'threshold': limits[model], 'normal_fpr': float(alarm.mean()),
                             'mean_score': float(score.mean()),
                             'alarm_episodes_per_hour': float(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()
                                                              / (len(score) / 3600))})
        pd.DataFrame(rows).to_csv(OUT / 'normal_scores.csv', index=False)
        write_json(OUT / 'thresholds.json', limits)
        targets = json.loads((DATA / 'columns.json').read_text())['targets']
        pd.DataFrame([{'period': role, 'target': name,
                       'mse': float(np.square(error.astype(np.float64)).mean(0)[j])}
                      for role, error in residuals.items() for j, name in enumerate(targets)]
                     ).to_csv(OUT / 'channel_mse.csv', index=False)
        # These two models are pointwise: only the injected 128 points need recomputation.
        cases = []
        selected = np.linspace(0, len(residuals['train3']) // WIDTH - 1, 8, dtype=int)
        with (DATA / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        for window in selected:
            lo = int(window * WIDTH + (WIDTH - 128) // 2)
            clean = np.array(real[3][lo:lo+128, :15], order='C')
            for channel, name in enumerate(targets):
                for sign in (-1, 1):
                    changed = clean.copy()
                    changed[:, channel] += sign * 3
                    error = (changed - pca.inverse_transform(pca.transform(changed))).astype(np.float64)
                    rank = np.argsort(-np.square(error).mean(0), kind='stable')
                    predictions = {'pca-time': np.square(error).mean(1),
                                   'if': -forest.score_samples(changed)}
                    raw = changed[:, channel] * scaler.scale_[channel] + scaler.mean_[channel]
                    for model, score in predictions.items():
                        alarm = score > limits[model]
                        clean_alarm = scores['train3'][model][lo:lo+128] > limits[model]
                        cases.append({'model': model, 'window': int(window), 'target': name, 'sign': sign,
                                      'coverage': float(alarm.mean()),
                                      'preexisting_alarm_coverage': float(clean_alarm.mean()),
                                      'new_alarm_coverage': float((alarm & ~clean_alarm).mean()),
                                      'hit': bool(alarm.any()),
                                      'target_hit1': bool(rank[0] == channel) if model == 'pca-time' else None,
                                      'target_hit3': bool(channel in rank[:3]) if model == 'pca-time' else None,
                                      'joint_hit1': bool(alarm.any() and rank[0] == channel) if model == 'pca-time' else None,
                                      'out_of_valve_bounds_fraction': float(((raw < 0) | (raw > 100)).mean())
                                      if name.endswith('Z') and 'CV' in name else None})
        pd.DataFrame(cases).to_csv(OUT / 'partial_shift_cases.csv', index=False)
        write_json(OUT / 'manifest.json', {
            'fit_points': len(fit), 'features': 15, 'pca_components': int(pca.n_components_),
            'pca_explained_variance': float(pca.explained_variance_ratio_.sum()),
            'pca_fit_seconds': pca_seconds, 'if_fit_seconds': if_seconds,
            'normal_only': True, 'train4_used': False,
            'data_manifest_sha256': sha(DATA / 'manifest.json'), 'models_sha256': sha(OUT / 'models.pkl'),
            'source_sha256': sha(HERE / 'baselines.py')})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
