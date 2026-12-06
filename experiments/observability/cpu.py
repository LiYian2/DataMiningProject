"""Fit small, fixed-capacity controls; evaluate normal transfer and response atlas."""
import argparse
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from common import (ROOT, HERE, WIDTH, HISTORY, HORIZONS, COMPOSITES, dataset, sha,
                    write_json, lagged, primitives, combine, directions,
                    specifications, changed_window, case_metrics, preflight, linear_response)


def fit_ar(data, horizon):
    d = len(data['columns'])
    n = 0; sx = np.zeros((d, 5)); sy = np.zeros(d)
    sxx = np.zeros((d, 5, 5)); sxy = np.zeros((d, 5))
    for r, a, b in data['fit']:
        for start in range(a+HISTORY, b, 8192):
            idx = np.arange(start, min(start+8192, b))
            x = lagged(data['arrays'][r], idx, horizon).astype(np.float64)
            y = data['arrays'][r][idx].astype(np.float64)
            n += len(idx); sx += x.sum(0); sy += y.sum(0)
            sxx += np.einsum('ndk,ndl->dkl', x, x)
            sxy += np.einsum('ndk,nd->dk', x, y)
    xm, ym = sx/n, sy/n
    covariance = sxx/n - np.einsum('dk,dl->dkl', xm, xm)
    rhs = sxy/n - xm*ym[:, None]
    coefficient = np.linalg.solve(covariance + .001*np.eye(5), rhs[..., None])[..., 0]
    intercept = ym - (xm*coefficient).sum(1)
    return dict(horizon=horizon, coefficient=coefficient, intercept=intercept,
                fit_examples=n, parameters=6*d, ridge_mean_loss_alpha=.001)


def fit_loo(fit):
    x = fit.astype(np.float64); mu = x.mean(0); x -= mu
    covariance = x.T @ x / len(x)
    d = x.shape[1]; coefficient = np.zeros((d, d))
    for j in range(d):
        other = np.arange(d) != j
        coefficient[other, j] = np.linalg.solve(covariance[np.ix_(other, other)] + .001*np.eye(d-1),
                                               covariance[other, j])
    assert np.array_equal(coefficient.diagonal(), np.zeros(d))
    return dict(coefficient=coefficient, intercept=mu-mu@coefficient,
                parameters=d*d, fit_examples=len(x), ridge_mean_loss_alpha=.001)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['hai', 'swat'])
    args = parser.parse_args()
    out = ROOT / 'results/observability' / f'{args.dataset}-cpu-v1'
    out.mkdir(parents=True, exist_ok=False)
    for filename in ('common.py', 'cpu.py', 'cpu.sbatch', 'PROTOCOL.md'):
        (out/filename).write_bytes((HERE/filename).read_bytes())
    write_json(out/'status.json', dict(status='RUNNING', job_id=os.environ.get('SLURM_JOB_ID')))
    started = time.perf_counter()
    try:
        checks = preflight()
        data = dataset(args.dataset)
        fit = np.ascontiguousarray(np.concatenate([data['arrays'][r][a:b] for r, a, b in data['fit']]))
        if args.dataset == 'hai':
            source = ROOT / 'results/relations/baselines-2021'
            with (source/'models.pkl').open('rb') as f:
                models = pickle.load(f)
            data['sources'][str(source.relative_to(ROOT)/'models.pkl')] = sha(source/'models.pkl')
        else:
            models = {'pca': PCA(n_components=.95, svd_solver='full').fit(fit),
                      'if': IsolationForest(n_estimators=100, max_samples=256,
                                            random_state=2021, n_jobs=4).fit(fit)}
        for h in HORIZONS:
            models[f'ar{h}'] = fit_ar(data, h)
        models['loo'] = fit_loo(fit)
        # Only the designated target is changed; its own LOO forecast is invariant.
        trial = fit[:20].astype(np.float64)
        for j in range(fit.shape[1]):
            delta = np.zeros_like(trial); delta[:, j] = 7
            assert np.array_equal(delta @ models['loo']['coefficient'][:, j], np.zeros(len(trial)))
        checks['loo_self_invariance'] = True
        entries = directions(models['pca'], fit, data['columns'])
        vectors = {e[0]: e[1] for e in entries}
        specs = specifications(data, entries)
        write_json(out/'case_specs.json', specs)
        np.savez(out/'directions.npz', **vectors)
        with (out/'models.pkl').open('wb') as f:
            pickle.dump(models, f)
        with (out/'scaler.pkl').open('wb') as f:
            pickle.dump(data['scaler'], f)
        write_json(out/'data_contract.json', {k: data[k] for k in
                   ('name', 'columns', 'fit', 'periods', 'development', 'sources')})
        pd.DataFrame([dict(model=f'ar{h}', target=target, coefficient_sum=float(models[f'ar{h}']['coefficient'][j].sum()),
                           interior_constant_residual_gain=float(1-models[f'ar{h}']['coefficient'][j].sum()))
                      for h in HORIZONS for j, target in enumerate(data['columns'])]).to_csv(out/'copying_coefficients.csv', index=False)
        write_json(out/'checks.json', checks)
        normal = {}; replays = []
        for period, (r, a, b) in data['periods'].items():
            scores, energy, residual = primitives(data['arrays'][r], a, b, models)
            normal[period] = (scores, energy)
            if args.dataset == 'hai':
                old_period = 'train3' if period == 'development' else period
                offset = HISTORY if period == 'development' else 0
                old_error = np.load(source/f'pca_{old_period}_residuals.npy')[offset:]
                assert np.array_equal(residual, old_error), f'PCA residual replay {period}'
                for new_name, old_name in [('pca-q', 'pca-time'), ('iforest', 'if')]:
                    old_score = np.load(source/f'{old_name}_{old_period}_scores.npy')[offset:]
                    assert np.array_equal(scores[new_name], old_score), f'Score replay {period} {new_name}'
                    replays.append(dict(period=period, model=new_name, max_difference=0))
        references = {m: float(np.quantile(np.concatenate([s[m] for name, (s, _) in normal.items()
                                                          if name.startswith('validation')]), .99))
                      for m in normal['validation1'][0]}
        assert all(references[m] > 1e-12 for members in COMPOSITES.values() for m in members)
        normal = {p: combine(s, e, references) for p, (s, e) in normal.items()}
        limits = {m: float(np.quantile(np.concatenate([s[m] for name, (s, _) in normal.items()
                                                      if name.startswith('calibration')]), .99))
                  for m in normal['validation1'][0]}
        if args.dataset == 'hai':
            old_limits = __import__('json').loads((source/'thresholds.json').read_text())
            assert limits['pca-q'] == old_limits['pca-time'] and limits['iforest'] == old_limits['if']
        write_json(out/'historical_replay.json', replays)
        write_json(out/'calibration.json', dict(references=references, thresholds=limits,
                   effective_thresholds={name: {m: limits[name]*references[m] for m in members}
                                         for name, members in COMPOSITES.items()}))
        rows = []
        for period, (scores, _) in normal.items():
            np.savez_compressed(out/f'{period}_scores.npz', **scores)
            for model, values in scores.items():
                alarm = values > limits[model]
                rows.append(dict(period=period, model=model, points=len(values), mean_score=float(values.mean()),
                                 normal_fpr=float(alarm.mean()), threshold=limits[model],
                                 episodes_per_hour=float(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()/(len(alarm)/3600))))
        pd.DataFrame(rows).to_csv(out/'normal.csv', index=False)
        del normal
        rows = []; input_rows = []; responses = []; floor, ceiling = fit.min(0), fit.max(0)
        clean_cache = {}
        for spec in specs:
            clean, changed, a, b = changed_window(data, spec, vectors)
            key = (spec['window'], spec['pattern'])
            if key not in clean_cache:
                s, e, _ = primitives(clean, a, b+HISTORY, models)
                clean_cache[key] = combine(s, e, references)
            baseline, _ = clean_cache[key]
            s, e, _ = primitives(changed, a, b+HISTORY, models)
            scores, energy = combine(s, e, references)
            rows.extend(case_metrics(scores, energy, baseline, limits, spec, b-a))
            delta = changed[a:b].astype(np.float64)-clean[a:b]
            total_input_energy = np.square(delta).sum()
            response = linear_response(changed.astype(np.float64)-clean, a, b, models)
            for model, value in response.items():
                responses.append(dict(case_id=spec['case_id'], model=model,
                    event_response_energy_ratio=float(np.square(value).sum()/total_input_energy),
                    interior132_response_energy_ratio=float(np.square(value[HISTORY:]).sum()/np.square(delta[HISTORY:]).sum())
                    if len(value)>HISTORY else None))
            input_rows.append(dict(case_id=spec['case_id'], input_energy=float(np.square(delta).sum(1).mean()),
                                   changed_points=int(np.any(delta != 0, axis=1).sum()),
                                   max_absolute_standardized_change=float(np.abs(delta).max()),
                                   outside_fit_range_fraction=float(np.any((changed[a:b]<floor)|(changed[a:b]>ceiling), axis=1).mean())))
            if spec['case_id'] % 100 == 0:
                print(dict(dataset=args.dataset, case=spec['case_id'], total=len(specs)), flush=True)
        pd.DataFrame(rows).to_csv(out/'cases.csv', index=False)
        pd.DataFrame(input_rows).to_csv(out/'input_audit.csv', index=False)
        pd.DataFrame(responses).to_csv(out/'linear_response.csv', index=False)
        write_json(out/'manifest.json', dict(dataset=args.dataset, cases=len(specs), models=sorted(limits),
                   fit_points=len(fit), dimensions=fit.shape[1], pca_components=int(models['pca'].n_components_),
                   eligible_single_targets=len(entries)-2,
                   parameters={f'ar{h}': models[f'ar{h}']['parameters'] for h in HORIZONS},
                   ar_fit_examples=models['ar1']['fit_examples'], loo_parameters=models['loo']['parameters'],
                   attack_data_used=False, train4_used=False, source_hashes={n: sha(HERE/n) for n in
                   ('common.py', 'cpu.py', 'cpu.sbatch', 'PROTOCOL.md')},
                   model_sha256=sha(out/'models.pkl'), python=sys.version,
                   elapsed_seconds=time.perf_counter()-started))
        write_json(out/'status.json', dict(status='COMPLETED', job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        write_json(out/'status.json', dict(status='FAILED', job_id=os.environ.get('SLURM_JOB_ID'), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
