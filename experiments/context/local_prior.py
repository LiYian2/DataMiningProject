"""Six verified valve relations vs shuffled and generic sparse controls."""
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from audit_normal import pair, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/context/conditional-pilot-2021'
OUT = ROOT / 'results/context/local-prior-2021'
VALVES = ['FCV01', 'FCV02', 'FCV03', 'LCV01', 'PCV01', 'PCV02']


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['local_prior.py', 'LOCAL_PRIOR_PROTOCOL.md']:
        (OUT / name).write_text(Path(__file__).with_name(name).read_text())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        start = time.perf_counter()
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        with (SOURCE / 'models.pkl').open('rb') as stream:
            saved = pickle.load(stream)
        hai1, end1, _ = pair(1); hai2, end2, _ = pair(2)
        y1 = saved['target_scaler'].transform(hai1[cfg['targets']])
        y2 = saved['target_scaler'].transform(hai2[cfg['targets']])
        e1 = saved['end_pca'].transform(saved['end_scaler'].transform(end1[cfg['extra_context']]))
        e2 = saved['end_pca'].transform(saved['end_scaler'].transform(end2[cfg['extra_context']]))
        c1 = hai1[cfg['existing_context']].to_numpy(); c2 = hai2[cfg['existing_context']].to_numpy()
        names = cfg['existing_context'] + [f'End-fit-PC{i+1}' for i in range(15)]
        original = saved['ridge']['ridge-internal']
        x1 = original['input_scaler'].transform(np.c_[c1, e1])
        x2 = original['input_scaler'].transform(np.c_[c2, e2])
        dense1, dense2 = original['model'].predict(x1), original['model'].predict(x2)
        f, c0, cend = cfg['fit_end'], cfg['threshold_start'], cfg['threshold_end']
        fits = {'dense': []}
        prediction1, prediction2 = {'dense': dense1}, {'dense': dense2}
        selections = []
        xf = x1[:f] - x1[:f].mean(0)
        for mode in ['physical', 'shuffled', 'generic-sparse']:
            prediction1[mode], prediction2[mode] = dense1.copy(), dense2.copy()
            fits[mode] = []
            for i, valve in enumerate(VALVES):
                j = cfg['targets'].index('P1_' + valve + 'Z')
                yf = y1[:f, j] - y1[:f, j].mean()
                den = np.linalg.norm(xf, axis=0) * np.linalg.norm(yf)
                corr = np.divide(xf.T @ yf, den, out=np.zeros(len(names)), where=den > 1e-12)
                if mode == 'generic-sparse':
                    selected = int(np.argmax(np.abs(corr)))
                else:
                    partner = valve if mode == 'physical' else VALVES[(i + 1) % len(VALVES)]
                    selected = names.index('P1_' + partner + 'D')
                model = Ridge(alpha=1).fit(x1[:f, [selected]], y1[:f, j])
                prediction1[mode][:, j] = model.predict(x1[:, [selected]])
                prediction2[mode][:, j] = model.predict(x2[:, [selected]])
                fits[mode].append((j, selected, model))
                selections.append({'variant': mode, 'target': cfg['targets'][j],
                    'selected_input': names[selected], 'fit_pearson': float(corr[selected]),
                    'coefficient': float(model.coef_[0]), 'intercept': float(model.intercept_)})
        pd.DataFrame(selections).to_csv(OUT / 'selected_relations.csv', index=False)
        residuals, scores, thresholds, normal = {}, {}, {}, []
        for mode in prediction1:
            residuals[mode] = y2 - prediction2[mode]
            scores[mode] = np.square(residuals[mode]).mean(1)
            cal = np.square(y1[c0:cend] - prediction1[mode][c0:cend]).mean(1)
            assert np.isfinite(scores[mode]).all() and np.isfinite(cal).all()
            thresholds[mode] = float(np.quantile(cal, .99))
            np.save(OUT / f'{mode}_train2_scores.npy', scores[mode])
            np.save(OUT / f'{mode}_calibration_scores.npy', cal)
            normal.append({'model': mode, 'normal_train2_mse': float(scores[mode].mean()),
                'normal_train2_fpr': float((scores[mode] > thresholds[mode]).mean()),
                'normal_validation_mse': float(np.square(y1[f:cfg['validation_end']] - prediction1[mode][f:cfg['validation_end']]).mean()),
                'threshold': thresholds[mode], 'calibration_fpr': float((cal > thresholds[mode]).mean()),
                'effective_regression_coefficients_including_intercepts': 15*30 if mode == 'dense' else 9*30+6*2})
        assert np.array_equal(scores['dense'], np.load(SOURCE / 'ridge-internal_train2_scores.npy'))
        pd.DataFrame(normal).to_csv(OUT / 'normal_transfer.csv', index=False)
        width = cfg['window']
        windows = np.linspace(0, len(y2)//width-1, cfg['counterfactual_windows'], dtype=int)
        cases = []
        for window in windows:
            for length in cfg['perturbation_lengths']:
                a = int(window*width + (width-length)//2); b = a+length
                for j, target in enumerate(cfg['targets']):
                    for sign in (-1, 1):
                        for mode, residual in residuals.items():
                            changed = residual[a:b].copy(); changed[:, j] += sign*cfg['shift_fit_std']
                            error = np.square(changed); alarm = error.mean(1) > thresholds[mode]
                            clean = scores[mode][a:b] > thresholds[mode]
                            rank = np.argsort(-error.mean(0), kind='stable')
                            cases.append({'model': mode, 'window': int(window), 'length': length,
                                'channel': target, 'sign': sign, 'coverage': float(alarm.mean()),
                                'new_alarm_coverage': float((alarm & ~clean).mean()), 'hit': bool(alarm.any()),
                                'target_hit1': bool(rank[0] == j), 'target_hit3': bool(j in rank[:3]),
                                'joint_hit1': bool(alarm.any() and rank[0] == j),
                                'joint_hit3': bool(alarm.any() and j in rank[:3])})
        cases = pd.DataFrame(cases)
        cases.to_csv(OUT / 'all_target_perturbations.csv', index=False)
        cases.groupby(['model','length']).agg(cases=('hit','size'), mean_coverage=('coverage','mean'),
            new_alarm_coverage=('new_alarm_coverage','mean'), hit_fraction=('hit','mean'),
            target_hit1=('target_hit1','mean'), target_hit3=('target_hit3','mean'),
            joint_hit1=('joint_hit1','mean'), joint_hit3=('joint_hit3','mean')).to_csv(OUT / 'target_perturbation_summary.csv')
        mismatch = []
        for k, window in enumerate(windows):
            a = int(window*width); b=a+width
            r = int(windows[(k+1) % len(windows)]*width)
            changed = original['input_scaler'].transform(np.c_[c2[a:b], e2[r:r+width]])
            dense = original['model'].predict(changed)
            for mode, replacements in fits.items():
                predicted = dense.copy()
                for j, selected, model in replacements:
                    predicted[:, j] = model.predict(changed[:, [selected]])
                alarm = np.square(y2[a:b]-predicted).mean(1) > thresholds[mode]
                mismatch.append({'model': mode, 'window': int(window),
                    'clean_target_alarm_fraction': float((scores[mode][a:b] > thresholds[mode]).mean()),
                    'changed_context_target_alarm_fraction': float(alarm.mean())})
        pd.DataFrame(mismatch).to_csv(OUT / 'context_mismatch.csv', index=False)
        with (OUT / 'local_models.pkl').open('xb') as stream:
            pickle.dump({'original_source': str(SOURCE), 'fits': fits, 'config': cfg}, stream)
        write_json(OUT / 'manifest.json', {'normal_only': True, 'train2_role': 'development',
            'normal_train3_train4_used': False, 'real_attack_files_used': False,
            'elapsed_seconds': time.perf_counter()-start,
            'interpretation': 'Hard one-context-per-valve predictor control; not a CATCH soft prior or validated physical-cause model.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(normal).to_string(index=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
