"""Audit the frozen context pilot; no refit, threshold change or attack labels."""
import json
import os
from pathlib import Path
import pickle
import traceback

import numpy as np
import pandas as pd

from audit_normal import pair, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/context/conditional-pilot-2021'
OUT = ROOT / 'results/context/conditional-pilot-diagnosis-2021'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / Path(__file__).name).write_text(Path(__file__).read_text())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        with (SOURCE / 'models.pkl').open('rb') as stream:
            models = pickle.load(stream)
        hai1, end1, _ = pair(1)
        hai2, end2, _ = pair(2)
        f, c0, c1 = cfg['fit_end'], cfg['threshold_start'], cfg['threshold_end']
        y2 = models['target_scaler'].transform(hai2[cfg['targets']])
        c2 = hai2[cfg['existing_context']].to_numpy()
        e2 = models['end_pca'].transform(models['end_scaler'].transform(end2[cfg['extra_context']]))
        # Replay Gaussian inputs in exactly the same generation order as the pilot.
        rng = np.random.default_rng(cfg['seed'])
        rng.normal(size=(len(hai1), len(cfg['targets'])))
        noise2 = rng.normal(size=y2.shape)
        inputs = {'ridge-scada': c2, 'ridge-internal': np.c_[c2, e2],
                  'ridge-duplicate': np.c_[c2, y2], 'ridge-noise': np.c_[c2, noise2]}
        residuals = {'global': y2.copy(),
                     'pca': y2 - models['pca'].inverse_transform(models['pca'].transform(y2))}
        jacobians = {name: np.zeros((15, 15)) for name in ['global', *inputs]}
        jacobians['pca'] = models['pca'].components_.T @ models['pca'].components_
        for name, x in inputs.items():
            saved = models['ridge'][name]
            residuals[name] = y2 - saved['model'].predict(saved['input_scaler'].transform(x))
        duplicate = models['ridge']['ridge-duplicate']
        jacobians['ridge-duplicate'] = duplicate['model'].coef_[:, -15:].T / duplicate['input_scaler'].scale_[-15:, None]
        table = pd.read_csv(SOURCE / 'normal_transfer.csv').set_index('model')
        scores = {name: np.load(SOURCE / f'{name}_train2_scores.npy') for name in table.index}
        replay = {}
        for name, residual in residuals.items():
            error = np.abs(np.square(residual).mean(1) - scores[name])
            replay[name] = float(error.max())
            assert np.allclose(error, 0, atol=1e-12, rtol=0)

        # Exact constants must be counted by distinct values, not floating variance.
        corrections = []
        for view, frame in [('hai', hai1), ('end', end1)]:
            for channel in frame:
                v = frame[channel].iloc[:f]
                if v.nunique() == 1 and v.var(ddof=0) != 0:
                    corrections.append({'view': view, 'channel': channel, 'unique_values': 1,
                                        'variance_roundoff': float(v.var(ddof=0))})
        write_json(OUT / 'constant_count_correction.json', {
            'hai_exact_constants': int(hai1.iloc[:f].nunique().eq(1).sum()),
            'end_exact_constants': int(end1.iloc[:f].nunique().eq(1).sum()),
            'nonzero_variance_from_roundoff': corrections,
            'old_summary_preserved': 'normal-audit-v2/summary.json used variance == 0; prefer unique-value counts.'})
        scaler_rows = []
        scalers = {'target': models['target_scaler'], 'extra': models['end_scaler'],
                   **{name: item['input_scaler'] for name, item in models['ridge'].items()}}
        for name, scaler in scalers.items():
            assert np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all()
            for i in np.flatnonzero(scaler.var_ < 0):
                scaler_rows.append({'scaler': name, 'column_index': int(i),
                                    'variance': float(scaler.var_[i]), 'applied_scale': float(scaler.scale_[i])})
        write_json(OUT / 'scaler_warning_audit.json', {
            'negative_variances': scaler_rows, 'all_scales_finite_positive': True,
            'all_replayed_scores_match': replay,
            'interpretation': 'Inspect tiny negative floating variances and applied scales; no model is refit or result silently replaced.'})

        # Describe normal false alarms and their channel contributions by hour.
        hourly, contribution = [], []
        for name, score in scores.items():
            threshold = table.loc[name, 'threshold']
            for a in range(0, len(score), 3600):
                b = min(a + 3600, len(score))
                hourly.append({'model': name, 'start': a, 'end': b,
                               'timestamp': str(hai2.index[a]),
                               'score_over_threshold_mean': float(score[a:b].mean() / threshold),
                               'normal_fpr': float((score[a:b] > threshold).mean())})
            if name in residuals:
                error = np.square(residuals[name])
                alarm = score > threshold
                for j, target in enumerate(cfg['targets']):
                    contribution.append({'model': name, 'target': target,
                        'error_share_all_normal': float(error[:, j].sum() / error.sum()),
                        'error_share_normal_alarms': float(error[alarm, j].sum() / error[alarm].sum())})
        pd.DataFrame(hourly).to_csv(OUT / 'normal_hours.csv', index=False)
        pd.DataFrame(contribution).to_csv(OUT / 'normal_alarm_contributions.csv', index=False)

        # Subtract pre-existing alarms so synthetic coverage cannot get credit for them.
        cases = pd.read_csv(SOURCE / 'all_target_perturbations.csv')
        corrected = []
        for case in cases.itertuples(index=False):
            j = cfg['targets'].index(case.channel)
            a = case.window * cfg['window'] + (cfg['window'] - case.length) // 2
            b = a + case.length
            base_alarm = scores[case.model][a:b] > table.loc[case.model, 'threshold']
            shift = case.sign * cfg['shift_fit_std']
            if case.model == 'iforest':
                modified = y2[a:b].copy(); modified[:, j] += shift
                changed = -models['iforest'].score_samples(modified)
            else:
                direction = -jacobians[case.model][j].copy(); direction[j] += 1
                changed = np.square(residuals[case.model][a:b] + shift * direction).mean(1)
            alarm = changed > table.loc[case.model, 'threshold']
            assert abs(alarm.mean() - case.coverage) < 1e-14
            corrected.append({'model': case.model, 'length': case.length, 'window': case.window,
                              'channel': case.channel, 'sign': case.sign,
                              'base_coverage': float(base_alarm.mean()),
                              'perturbed_coverage': float(alarm.mean()),
                              'new_alarm_coverage': float((alarm & ~base_alarm).mean()),
                              'net_coverage_change': float(alarm.mean() - base_alarm.mean()),
                              'new_alarm_hit': bool((alarm & ~base_alarm).any())})
        corrected = pd.DataFrame(corrected)
        corrected.to_csv(OUT / 'perturbations_adjusted.csv', index=False)
        corrected.groupby(['model', 'length']).agg(
            cases=('window', 'size'), clean_normal_alarm_fraction=('base_coverage', 'mean'),
            perturbed_coverage=('perturbed_coverage', 'mean'),
            new_alarm_coverage=('new_alarm_coverage', 'mean'),
            net_coverage_change=('net_coverage_change', 'mean'),
            new_alarm_hit=('new_alarm_hit', 'mean')).to_csv(OUT / 'perturbations_adjusted_summary.csv')
        mismatch = pd.read_csv(SOURCE / 'context_mismatch.csv')
        write_json(OUT / 'summary.json', {
            'normal_mse_reduction_internal_vs_scada': float(1-table.loc['ridge-internal', 'train2_mse']/table.loc['ridge-scada', 'train2_mse']),
            'context_mismatch_clean_target_alarm_fraction': float(mismatch.original_target_alarm_fraction.mean()),
            'context_mismatch_changed_target_alarm_fraction': float(mismatch.mismatched_context_target_alarm_fraction.mean()),
            'caveat': 'Mismatched context is an inconsistent observation, but residual on a healthy target does not identify the corrupted channel. Synthetic cases are dependent and not real attack trials.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
