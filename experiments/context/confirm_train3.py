"""Frozen normal train3 confirmation of all CPU pilot and local-prior models."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd

from audit_normal import read_features, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/context/conditional-pilot-2021'
LOCAL = ROOT / 'results/context/local-prior-2021'
OUT = ROOT / 'results/context/train3-confirmation-2021'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['confirm_train3.py', 'TRAIN3_FREEZE.md', 'train3_source_freeze.json']:
        (OUT / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        frozen = json.loads(Path(__file__).with_name('train3_source_freeze.json').read_text())
        for relative, digest in frozen['files'].items():
            assert sha(ROOT / relative) == digest, f'Frozen source changed: {relative}'
        download = json.loads((ROOT / 'dataset/context_train3_download.json').read_text())
        for entry in download['files']:
            path = ROOT / 'dataset' / entry['file']
            assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        hai = read_features(ROOT / 'dataset/hai-23.05/hai-train3.csv', 86)
        end = read_features(ROOT / 'dataset/haiend-23.05/end-train3.csv', 225)
        common = hai.index.intersection(end.index, sort=False)
        assert len(common) > 2048 and common.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
        for frame in [hai, end]:
            excluded = frame.index.difference(common)
            assert ((excluded < common[0]) | (excluded > common[-1])).all()
        for previous in json.loads((SOURCE / 'manifest.json').read_text())['data']:
            assert not ((common >= previous['paired_range'][0]) & (common <= previous['paired_range'][1])).any()
        alignment = {'hai_rows': len(hai), 'end_rows': len(end), 'paired_rows': len(common),
                     'hai_unmatched': list(map(str, hai.index.difference(common))),
                     'end_unmatched': list(map(str, end.index.difference(common))),
                     'paired_range': list(map(str, [common[0], common[-1]]))}
        hai, end = hai.loc[common], end.loc[common]
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        with (SOURCE / 'models.pkl').open('rb') as stream:
            saved = pickle.load(stream)
        with (LOCAL / 'local_models.pkl').open('rb') as stream:
            local = pickle.load(stream)
        y = saved['target_scaler'].transform(hai[cfg['targets']])
        context = hai[cfg['existing_context']].to_numpy()
        extra = saved['end_pca'].transform(saved['end_scaler'].transform(end[cfg['extra_context']]))
        noise = np.random.default_rng(2024).normal(size=y.shape)
        inputs = {'ridge-scada': context, 'ridge-internal': np.c_[context, extra],
                  'ridge-duplicate': np.c_[context, y], 'ridge-noise': np.c_[context, noise]}
        residuals = {'global': y.copy()}
        jacobians = {'global': np.zeros((15, 15))}
        for name, x in inputs.items():
            fit = saved['ridge'][name]
            residuals[name] = y - fit['model'].predict(fit['input_scaler'].transform(x))
            jacobians[name] = np.zeros((15, 15))
        copy = saved['ridge']['ridge-duplicate']
        jacobians['ridge-duplicate'] = copy['model'].coef_[:, -15:].T / copy['input_scaler'].scale_[-15:, None]
        internal = saved['ridge']['ridge-internal']
        x = internal['input_scaler'].transform(inputs['ridge-internal'])
        dense = internal['model'].predict(x)
        assert np.array_equal(residuals['ridge-internal'], y-dense)
        for mode, replacements in local['fits'].items():
            if mode == 'dense':
                continue
            estimate = dense.copy()
            for j, selected, model in replacements:
                estimate[:, j] = model.predict(x[:, [selected]])
            name = 'local-' + mode
            residuals[name] = y-estimate
            jacobians[name] = np.zeros((15, 15))
        pca = saved['pca']
        residuals['pca'] = y - pca.inverse_transform(pca.transform(y))
        jacobians['pca'] = pca.components_.T @ pca.components_
        scores = {name: np.square(value).mean(1) for name, value in residuals.items()}
        scores['iforest'] = -saved['iforest'].score_samples(y)
        thresholds = dict(zip(*pd.read_csv(SOURCE / 'normal_transfer.csv')[['model','threshold']].to_numpy().T))
        for row in pd.read_csv(LOCAL / 'normal_transfer.csv').itertuples(index=False):
            if row.model != 'dense':
                thresholds['local-' + row.model] = row.threshold
        rows = []
        for name, score in scores.items():
            assert np.isfinite(score).all()
            np.save(OUT / f'{name}_scores.npy', score)
            alarm = score > thresholds[name]
            episodes = int(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum())
            rows.append({'model': name, 'points': len(score), 'normal_fpr': float(alarm.mean()),
                         'threshold_unchanged': float(thresholds[name]),
                         'normal_mse': float(score.mean()) if name != 'iforest' else None,
                         'false_alarm_episodes_per_hour': episodes/(len(score)/3600)})
        pd.DataFrame(rows).to_csv(OUT / 'normal_transfer.csv', index=False)
        width = cfg['window']
        windows = np.linspace(0, len(y)//width-1, cfg['counterfactual_windows'], dtype=int)
        cases = []
        for window in windows:
            for length in cfg['perturbation_lengths']:
                a = int(window*width + (width-length)//2); b=a+length
                for j, target in enumerate(cfg['targets']):
                    for sign in (-1, 1):
                        shift = sign*cfg['shift_fit_std']
                        for name, base in residuals.items():
                            direction = -jacobians[name][j].copy(); direction[j] += 1
                            error = np.square(base[a:b] + shift*direction)
                            alarm = error.mean(1) > thresholds[name]
                            clean = scores[name][a:b] > thresholds[name]
                            rank = np.argsort(-error.mean(0), kind='stable')
                            cases.append({'model': name, 'window': int(window), 'length': length, 'channel': target,
                                'sign': sign, 'coverage': float(alarm.mean()),
                                'new_alarm_coverage': float((alarm & ~clean).mean()), 'hit': bool(alarm.any()),
                                'target_hit1': bool(rank[0]==j), 'target_hit3': bool(j in rank[:3]),
                                'joint_hit1': bool(alarm.any() and rank[0]==j),
                                'joint_hit3': bool(alarm.any() and j in rank[:3])})
                        changed = y[a:b].copy(); changed[:, j] += shift
                        alarm = -saved['iforest'].score_samples(changed) > thresholds['iforest']
                        clean = scores['iforest'][a:b] > thresholds['iforest']
                        cases.append({'model': 'iforest', 'window': int(window), 'length': length, 'channel': target,
                            'sign': sign, 'coverage': float(alarm.mean()), 'new_alarm_coverage': float((alarm & ~clean).mean()),
                            'hit': bool(alarm.any()), 'target_hit1': None, 'target_hit3': None,
                            'joint_hit1': None, 'joint_hit3': None})
        cases = pd.DataFrame(cases)
        cases.to_csv(OUT / 'all_target_perturbations.csv', index=False)
        cases.groupby(['model','length']).agg(cases=('hit','size'), mean_coverage=('coverage','mean'),
            new_alarm_coverage=('new_alarm_coverage','mean'), hit_fraction=('hit','mean'),
            target_hit1=('target_hit1','mean'), target_hit3=('target_hit3','mean'),
            joint_hit1=('joint_hit1','mean'), joint_hit3=('joint_hit3','mean')).to_csv(OUT / 'target_perturbation_summary.csv')
        mismatch = []
        for k, window in enumerate(windows):
            a = int(window*width); b=a+width; r=int(windows[(k+1)%len(windows)]*width)
            changed = internal['input_scaler'].transform(np.c_[context[a:b], extra[r:r+width]])
            predicted = internal['model'].predict(changed)
            for mode, replacements in local['fits'].items():
                name = 'ridge-internal' if mode=='dense' else 'local-'+mode
                estimate = predicted.copy()
                for j, selected, model in replacements:
                    estimate[:, j] = model.predict(changed[:, [selected]])
                alarm = np.square(y[a:b]-estimate).mean(1) > thresholds[name]
                mismatch.append({'model': name, 'window': int(window),
                    'clean_target_alarm_fraction': float((scores[name][a:b]>thresholds[name]).mean()),
                    'changed_context_target_alarm_fraction': float(alarm.mean())})
        pd.DataFrame(mismatch).to_csv(OUT / 'context_mismatch.csv', index=False)
        write_json(OUT / 'manifest.json', {'normal_only': True, 'alignment': alignment, 'download': download,
            'training_updates': 0, 'threshold_updates': 0, 'train4_used': False, 'real_attack_files_used': False,
            'protocol_sha256': sha(Path(__file__).with_name('TRAIN3_FREEZE.md')),
            'elapsed_seconds': time.perf_counter()-begin,
            'caveat': 'Frozen local-model normal/synthetic confirmation; future architectures informed by these results cannot call train3 untouched.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
