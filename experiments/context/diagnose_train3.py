"""Replay train3 scores and explain the collapse of residual target ranking."""
import json
import os
from pathlib import Path
import pickle
import traceback

import numpy as np
import pandas as pd

from audit_normal import read_features, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/context/conditional-pilot-2021'
LOCAL = ROOT / 'results/context/local-prior-2021'
CONFIRM = ROOT / 'results/context/train3-confirmation-2021'
OUT = ROOT / 'results/context/train3-diagnosis-2021'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        with (SOURCE / 'models.pkl').open('rb') as stream: saved = pickle.load(stream)
        with (LOCAL / 'local_models.pkl').open('rb') as stream: local = pickle.load(stream)
        hai = read_features(ROOT / 'dataset/hai-23.05/hai-train3.csv', 86)
        end = read_features(ROOT / 'dataset/haiend-23.05/end-train3.csv', 225)
        common = hai.index.intersection(end.index, sort=False)
        hai, end = hai.loc[common], end.loc[common]
        y = saved['target_scaler'].transform(hai[cfg['targets']])
        extra = saved['end_pca'].transform(saved['end_scaler'].transform(end[cfg['extra_context']]))
        original = saved['ridge']['ridge-internal']
        x = original['input_scaler'].transform(np.c_[hai[cfg['existing_context']], extra])
        dense = original['model'].predict(x)
        thresholds = pd.read_csv(CONFIRM / 'normal_transfer.csv').set_index('model').threshold_unchanged
        channels, cases, summaries = [], [], {}
        windows = np.linspace(0, len(y)//cfg['window']-1, cfg['counterfactual_windows'], dtype=int)
        for mode, replacements in local['fits'].items():
            name = 'ridge-internal' if mode == 'dense' else 'local-'+mode
            predicted = dense.copy()
            for j, selected, model in replacements: predicted[:, j] = model.predict(x[:, [selected]])
            residual = y-predicted; square = np.square(residual)
            score = square.mean(1); stored = np.load(CONFIRM / f'{name}_scores.npy')
            delta = float(np.abs(score-stored).max())
            assert delta == 0, 'Replay mismatch: stop interpretation'
            alarm = score > thresholds[name]
            for j, target in enumerate(cfg['targets']):
                channels.append({'model': name, 'target': target,
                    'fit_mean_raw': float(saved['target_scaler'].mean_[j]),
                    'fit_std_raw': float(saved['target_scaler'].scale_[j]),
                    'train3_mean_raw': float(hai[target].mean()), 'train3_std_raw': float(hai[target].std(ddof=0)),
                    'mean_signed_residual_std_units': float(residual[:, j].mean()),
                    'mean_squared_residual': float(square[:, j].mean()),
                    'normal_residual_energy_share': float(square[:, j].sum()/square.sum()),
                    'normal_alarm_residual_energy_share': float(square[alarm, j].sum()/square[alarm].sum())})
            current = []
            for window in windows:
                a = int(window*cfg['window']); b=a+cfg['window']
                clean_rank = np.argsort(-square[a:b].mean(0), kind='stable')
                for j, target in enumerate(cfg['targets']):
                    for sign in [-1, 1]:
                        changed = residual[a:b].copy(); changed[:, j] += sign*cfg['shift_fit_std']
                        error = np.square(changed); rank = np.argsort(-error.mean(0), kind='stable')
                        row = {'model': name, 'window': int(window), 'injected_target': target, 'sign': sign,
                               'top1': cfg['targets'][rank[0]], 'clean_top1': cfg['targets'][clean_rank[0]],
                               'top1_correct': bool(rank[0]==j),
                               'top1_equals_clean': bool(rank[0]==clean_rank[0]),
                               'clean_top1_mse': float(square[a:b, clean_rank[0]].mean()),
                               'injected_target_mse': float(error[:, j].mean())}
                        current.append(row); cases.append(row)
            expected = pd.read_csv(CONFIRM / 'target_perturbation_summary.csv')
            observed = float(np.mean([r['top1_correct'] for r in current]))
            reference = float(expected[(expected.model==name)&(expected.length==2048)].target_hit1.iloc[0])
            assert abs(observed-reference) < 1e-14
            summaries[name] = {'score_replay_max_absolute_difference': delta,
                'full_shift_top1_exact_replay': observed,
                'fraction_top1_unchanged_from_clean': float(np.mean([r['top1_equals_clean'] for r in current])),
                'dominant_normal_error_target': cfg['targets'][int(np.argmax(square.mean(0)))]}
        pd.DataFrame(channels).to_csv(OUT / 'normal_residual_channels.csv', index=False)
        pd.DataFrame(cases).to_csv(OUT / 'ranking_cases.csv', index=False)
        write_json(OUT / 'summary.json', summaries)
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID'),
                                       'refit_or_threshold_changes': False})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
