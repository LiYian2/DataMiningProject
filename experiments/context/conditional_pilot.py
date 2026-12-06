"""Fixed normal-transfer and counterfactual pilot for controller conditioning.

This is a small scientific feasibility experiment, not a CATCH reproduction or a
new-architecture result. No real attack file or label is read.
"""
import hashlib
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_normal import pair, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/context/conditional-pilot-2021'
HERE = Path(__file__).parent


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for filename in ['conditional_pilot.py', 'PILOT_PROTOCOL.md', 'pilot_config.json']:
        (OUT / filename).write_text((HERE / filename).read_text())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        cfg = json.loads((HERE / 'pilot_config.json').read_text())
        assert json.loads((ROOT / 'results/context/normal-audit-v2/status.json').read_text())['status'] == 'COMPLETED'
        hai1, end1, info1 = pair(1)
        hai2, end2, info2 = pair(2)
        assert info1['original_hai_prefix_preserved']
        f, v = cfg['fit_end'], cfg['validation_end']
        c0, c1 = cfg['threshold_start'], cfg['threshold_end']
        targets = cfg['targets']; d = len(targets)
        assert d == cfg['extra_dimensions'] == 15
        target_scaler = StandardScaler().fit(hai1[targets].iloc[:f])
        y1 = target_scaler.transform(hai1[targets])
        y2 = target_scaler.transform(hai2[targets])
        context1 = hai1[cfg['existing_context']].to_numpy()
        context2 = hai2[cfg['existing_context']].to_numpy()
        end_scaler = StandardScaler().fit(end1[cfg['extra_context']].iloc[:f])
        e1 = end_scaler.transform(end1[cfg['extra_context']])
        e2 = end_scaler.transform(end2[cfg['extra_context']])
        end_pca = PCA(n_components=d, svd_solver='full').fit(e1[:f])
        extra1, extra2 = end_pca.transform(e1), end_pca.transform(e2)
        generator = np.random.default_rng(cfg['seed'])
        noise1 = generator.normal(size=(len(y1), d))
        noise2 = generator.normal(size=(len(y2), d))
        inputs = {
            'ridge-scada': (context1, context2),
            'ridge-internal': (np.c_[context1, extra1], np.c_[context2, extra2]),
            'ridge-duplicate': (np.c_[context1, y1], np.c_[context2, y2]),
            'ridge-noise': (np.c_[context1, noise1], np.c_[context2, noise2]),
        }
        residuals = {'global': y2.copy()}
        calibration = {'global': np.square(y1[c0:c1]).mean(1)}
        validation = {'global': float(np.square(y1[f:v]).mean())}
        jacobians = {'global': np.zeros((d, d))}
        fitted = {}
        for name, (x1, x2) in inputs.items():
            scaler = StandardScaler().fit(x1[:f])
            model = Ridge(alpha=cfg['ridge_alpha']).fit(scaler.transform(x1[:f]), y1[:f])
            predicted2 = model.predict(scaler.transform(x2))
            residuals[name] = y2 - predicted2
            calibration[name] = np.square(y1[c0:c1] - model.predict(scaler.transform(x1[c0:c1]))).mean(1)
            validation[name] = float(np.square(y1[f:v] - model.predict(scaler.transform(x1[f:v]))).mean())
            fitted[name] = {'model': model, 'input_scaler': scaler}
            jacobians[name] = np.zeros((d, d))
            if name == 'ridge-duplicate':
                # Input copies are regenerated after a target perturbation.
                jacobians[name] = model.coef_[:, -d:].T / scaler.scale_[-d:, None]
                for j in (0, d - 1):
                    changed = x2[:7].copy(); changed[:, -d + j] += 3
                    actual = model.predict(scaler.transform(changed)) - predicted2[:7]
                    assert np.allclose(actual, 3 * jacobians[name][j], atol=1e-8, rtol=1e-7)
        pca = PCA(n_components=.95, svd_solver='full').fit(y1[:f])
        predicted2 = pca.inverse_transform(pca.transform(y2))
        residuals['pca'] = y2 - predicted2
        calibration['pca'] = np.square(y1[c0:c1] - pca.inverse_transform(pca.transform(y1[c0:c1]))).mean(1)
        validation['pca'] = float(np.square(y1[f:v] - pca.inverse_transform(pca.transform(y1[f:v]))).mean())
        jacobians['pca'] = pca.components_.T @ pca.components_
        changed = y2[:7].copy(); changed[:, 0] += 3
        assert np.allclose(pca.inverse_transform(pca.transform(changed)) - predicted2[:7], 3 * jacobians['pca'][0])
        forest = IsolationForest(n_estimators=100, max_samples=256,
                                 random_state=cfg['seed'], n_jobs=4).fit(y1[:f])
        calibration['iforest'] = -forest.score_samples(y1[c0:c1])
        thresholds = {name: float(np.quantile(scores, .99)) for name, scores in calibration.items()}
        scores2 = {name: np.square(residual).mean(1) for name, residual in residuals.items()}
        scores2['iforest'] = -forest.score_samples(y2)
        rows = []
        for name, score in scores2.items():
            assert np.isfinite(score).all() and np.isfinite(calibration[name]).all()
            np.save(OUT / f'{name}_train2_scores.npy', score)
            np.save(OUT / f'{name}_calibration_scores.npy', calibration[name])
            rows.append({'model': name, 'normal_validation_mse': validation.get(name),
                         'train2_mse': float(score.mean()) if name != 'iforest' else None,
                         'normal_train2_fpr': float((score > thresholds[name]).mean()),
                         'threshold': thresholds[name],
                         'calibration_fpr': float((calibration[name] > thresholds[name]).mean())})
        pd.DataFrame(rows).to_csv(OUT / 'normal_transfer.csv', index=False)

        # Predetermined target perturbations. Linear Jacobians above are checked
        # against actual model calls, so all cases reuse predictions efficiently.
        width = cfg['window']
        window_ids = np.linspace(0, len(y2) // width - 1, cfg['counterfactual_windows'], dtype=int)
        cases = []
        for window_id in window_ids:
            start = int(window_id * width)
            for length in cfg['perturbation_lengths']:
                a = start + (width - length) // 2; b = a + length
                for channel in range(d):
                    for sign in (-1, 1):
                        shift = sign * cfg['shift_fit_std']
                        for name, base in residuals.items():
                            direction = -jacobians[name][channel].copy()
                            direction[channel] += 1
                            error = np.square(base[a:b] + shift * direction)
                            alarm = error.mean(1) > thresholds[name]
                            ranking = np.argsort(-error.mean(0), kind='stable')
                            hit1 = bool(ranking[0] == channel)
                            hit3 = bool(channel in ranking[:3])
                            cases.append({'model': name, 'window': int(window_id), 'channel': targets[channel],
                                          'length': length, 'sign': sign, 'coverage': float(alarm.mean()),
                                          'hit': bool(alarm.any()), 'target_hit1': hit1, 'target_hit3': hit3,
                                          'joint_hit1': bool(alarm.any() and hit1), 'joint_hit3': bool(alarm.any() and hit3)})
                        shifted = y2[a:b].copy(); shifted[:, channel] += shift
                        alarm = -forest.score_samples(shifted) > thresholds['iforest']
                        cases.append({'model': 'iforest', 'window': int(window_id), 'channel': targets[channel],
                                      'length': length, 'sign': sign, 'coverage': float(alarm.mean()), 'hit': bool(alarm.any()),
                                      'target_hit1': None, 'target_hit3': None, 'joint_hit1': None, 'joint_hit3': None})
        cases = pd.DataFrame(cases)
        cases.to_csv(OUT / 'all_target_perturbations.csv', index=False)
        cases.groupby(['model', 'length']).agg(cases=('hit', 'size'), hit_fraction=('hit', 'mean'),
            mean_coverage=('coverage', 'mean'), median_coverage=('coverage', 'median'),
            target_hit1=('target_hit1', 'mean'), target_hit3=('target_hit3', 'mean'),
            joint_hit1=('joint_hit1', 'mean'), joint_hit3=('joint_hit3', 'mean')).to_csv(OUT / 'target_perturbation_summary.csv')

        # Stress test: target remains normal; only the extra context is mismatched.
        model = fitted['ridge-internal']['model']; scaler = fitted['ridge-internal']['input_scaler']
        corruption = []
        for k, window_id in enumerate(window_ids):
            a = int(window_id * width); b = a + width
            replacement = int(window_ids[(k + 1) % len(window_ids)] * width)
            perturbed = np.c_[context2[a:b], extra2[replacement:replacement + width]]
            error = np.square(y2[a:b] - model.predict(scaler.transform(perturbed))).mean(1)
            corruption.append({'window': int(window_id), 'replacement_window': int(window_ids[(k + 1) % len(window_ids)]),
                               'original_target_alarm_fraction': float((scores2['ridge-internal'][a:b] > thresholds['ridge-internal']).mean()),
                               'mismatched_context_target_alarm_fraction': float((error > thresholds['ridge-internal']).mean())})
        pd.DataFrame(corruption).to_csv(OUT / 'context_mismatch.csv', index=False)
        channel_rows = []
        for name, base in residuals.items():
            for j, channel in enumerate(targets):
                channel_rows.append({'model': name, 'target': channel, 'normal_train2_mse': float(np.square(base[:, j]).mean())})
        pd.DataFrame(channel_rows).to_csv(OUT / 'target_normal_errors.csv', index=False)
        fit_constant = end1.iloc[:f].nunique().eq(1)
        changes = end2.loc[:, fit_constant].nunique().gt(1)
        write_json(OUT / 'normal_coverage_note.json', {'fit_constant_end_channels': int(fit_constant.sum()),
                   'fit_constant_but_varies_on_train2': changes[changes].index.tolist()})
        with (OUT / 'models.pkl').open('xb') as stream:
            pickle.dump({'targets': targets, 'target_scaler': target_scaler, 'end_scaler': end_scaler,
                         'end_pca': end_pca, 'ridge': fitted, 'pca': pca, 'iforest': forest}, stream)
        write_json(OUT / 'manifest.json', {'seed': cfg['seed'], 'normal_only': True,
            'target_count': d, 'existing_context_count': context1.shape[1], 'raw_extra_context_count': e1.shape[1],
            'extra_component_count': d, 'pca_target_components': int(pca.n_components_), 'data': [info1, info2],
            'elapsed_seconds': time.perf_counter() - begin,
            'protocol_sha256': hashlib.sha256((HERE / 'PILOT_PROTOCOL.md').read_bytes()).hexdigest(),
            'interpretation': 'Normal-transfer and synthetic target/context stress test only. No real-attack performance or CATCH novelty claim.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        print(cases.groupby('model').coverage.mean().to_string(), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
