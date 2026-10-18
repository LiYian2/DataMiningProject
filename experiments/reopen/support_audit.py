"""Normal-only target-excluded support diagnostic; no detector changes or GPU."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'results/relations/normal-data-2021'
MODELS = {'catch': ROOT / 'results/evidence_paths/reference-2021-v1',
          'loo': ROOT / 'results/evidence_paths/path-ridge-v1'}
OUT = ROOT / 'results/reopen/context-support-v1'
FIT_END, WIDTH, REG = 196608, 2048, .001
PERIODS = {f'{role}{r}': (r, a, b) for role, a, b in
           [('validation', 198656, 231424), ('calibration', 233472, 266240)]
           for r in (1, 2)}
PERIODS['train3'] = (3, 0, 124928)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def distance(x, indices, mean, inverse):
    z = np.asarray(x[:, indices], dtype=np.float64) - mean
    value = np.sum((z @ inverse) * z, axis=1)
    assert np.isfinite(value).all() and value.min() >= -1e-8
    return np.maximum(value, 0)


def risk_row(alarm, unsupported):
    n = len(alarm)
    assert alarm.shape == unsupported.shape
    accepted = ~unsupported
    return dict(points=n, unsupported_fraction=float(unsupported.mean()),
                original_alarm_fraction=float(alarm.mean()),
                alarm_and_unsupported_fraction=float((alarm & unsupported).mean()),
                alarm_and_supported_fraction=float((alarm & accepted).mean()),
                support_only_fraction=float((~alarm & unsupported).mean()),
                alarm_or_unsupported_fraction=float((alarm | unsupported).mean()),
                supported_points=int(accepted.sum()),
                supported_conditional_fpr=float(alarm[accepted].mean()) if accepted.any() else None)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write(OUT / 'status.json', {'status': 'RUNNING'})
    try:
        freeze = json.loads((HERE / 'SUPPORT_FREEZE.json').read_text())
        for group in ('source_sha256', 'input_sha256'):
            for name, digest in freeze[group].items():
                assert sha(ROOT / name) == digest, name
        shutil.copy2(HERE / 'SUPPORT_FREEZE.json', OUT / 'input_source_freeze.json')
        for name in freeze['source_sha256']:
            p = OUT / 'source' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, p)
        for folder in (DATA, *MODELS.values()):
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        columns = json.loads((DATA / 'columns.json').read_text())
        targets, base = columns['targets'], columns['base']
        assert len(targets) == 15 and len(base) == 29 and base[:15] == targets
        data_meta = json.loads((DATA / 'manifest.json').read_text())
        assert data_meta['fit_points'] == 2 * FIT_END and not data_meta['train4_used']
        real = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        sx, sxx, n = np.zeros(29), np.zeros((29, 29)), 0
        minimum, maximum = np.full(29, np.inf), np.full(29, -np.inf)
        for r in (1, 2):
            for start in range(0, FIT_END, 16384):
                x = np.asarray(real[r][start:min(start + 16384, FIT_END), :29], dtype=np.float64)
                assert np.isfinite(x).all()
                sx += x.sum(0); sxx += x.T @ x; n += len(x)
                minimum = np.minimum(minimum, x.min(0)); maximum = np.maximum(maximum, x.max(0))
        assert n == 2 * FIT_END
        mean = sx / n
        covariance = sxx / n - np.outer(mean, mean)
        covariance = (covariance + covariance.T) / 2
        pd.DataFrame([dict(input=name, fit_mean=mean[j], fit_std=np.sqrt(max(0, covariance[j, j])),
                           fit_min=minimum[j], fit_max=maximum[j], fit_constant=minimum[j] == maximum[j])
                      for j, name in enumerate(base)]).to_csv(OUT / 'fit_inputs.csv', index=False)
        np.savez(OUT / 'fit_moments.npz', mean=mean, covariance=covariance, minimum=minimum, maximum=maximum)
        contexts = {f'exclude:{target}': np.flatnonzero(np.arange(29) != j) for j, target in enumerate(targets)}
        contexts['non_target14'] = np.arange(15, 29)
        distances, outside, spectra, cutoffs, checks = {}, {}, [], {}, []
        for context, indices in contexts.items():
            cov = covariance[np.ix_(indices, indices)]
            eigen = np.linalg.eigvalsh(cov)
            assert eigen.min() > -1e-8
            inverse = np.linalg.inv(cov + REG * np.eye(len(indices)))
            spectra.append(dict(context=context, dimension=len(indices), eigenvalues=eigen.tolist(),
                numerical_rank=int((eigen > max(1e-12, eigen.max() * 1e-10)).sum()),
                condition_unregularized=float(eigen.max() / eigen.min()) if eigen.min() > 1e-12 else None,
                condition_regularized=float((eigen.max() + REG) / (eigen.min() + REG))))
            distances[context], outside[context] = {}, {}
            for period, (r, a, b) in PERIODS.items():
                x = real[r][a:b, :29]
                assert x.shape == (b-a, 29) and np.isfinite(x).all()
                distances[context][period] = np.concatenate([
                    distance(x[k:k+8192], indices, mean[indices], inverse) for k in range(0, len(x), 8192)])
                outside[context][period] = np.any((x[:, indices] < minimum[indices]) |
                                                       (x[:, indices] > maximum[indices]), axis=1)
            cutoffs[context] = float(np.quantile(np.concatenate([
                distances[context][f'calibration{r}'] for r in (1, 2)]), .99))
            fixture = np.array(real[1][:16, :29], copy=True)
            changed = fixture.copy()
            if context == 'non_target14':
                changed[:, :15] += 7
            else:
                changed[:, targets.index(context.removeprefix('exclude:'))] += 7
            equal = np.array_equal(distance(fixture, indices, mean[indices], inverse),
                                   distance(changed, indices, mean[indices], inverse))
            assert equal, context
            checks.append(dict(check='target_exclusion', context=context, exact=equal))
        write(OUT / 'covariance_spectra.json', spectra)
        write(OUT / 'support_cutoffs.json', cutoffs)
        error, scores, thresholds = {}, {}, {}
        for model, folder in MODELS.items():
            error[model], scores[model] = {}, {}
            thresholds[model] = json.loads((folder / 'thresholds.json').read_text())['time']
            for period, (_, a, b) in PERIODS.items():
                raw = np.load(folder / f'{period}_residuals.npy')
                expected_shape = ((b-a)//WIDTH, WIDTH, 15) if model == 'catch' else (b-a, 15)
                assert raw.shape == expected_shape and np.isfinite(raw).all()
                e = raw.astype(np.float64).reshape(-1, 15)
                score = np.square(e).mean(1)
                name = f'{period}_time_scores.npy' if model == 'catch' else f'{period}_scores.npy'
                assert np.array_equal(score, np.load(folder / name)), name
                checks.append(dict(check='old_score', model=model, period=period, exact=True))
                error[model][period], scores[model][period] = e, score
            replay = float(np.quantile(np.concatenate([scores[model][f'calibration{r}'] for r in (1, 2)]), .99))
            assert replay == thresholds[model]
            checks.append(dict(check='old_threshold', model=model, exact=True))
        support_rows, target_rows, triage, windows = [], [], [], []
        for period, (r, a, b) in PERIODS.items():
            values = np.asarray(real[r][a:b, :29], dtype=np.float64)
            flags = {key: distances[key][period] > cutoffs[key] for key in contexts}
            by_target = np.column_stack([flags[f'exclude:{target}'] for target in targets])
            union = by_target.any(1)
            for context in contexts:
                d = distances[context][period]
                support_rows.append(dict(period=period, context=context, points=b-a, cutoff=cutoffs[context],
                    unsupported_fraction=float(flags[context].mean()), context_outside_fit_box=float(outside[context][period].mean()),
                    distance_mean=float(d.mean()), distance_median=float(np.median(d)), distance_q99=float(np.quantile(d,.99))))
            for model in MODELS:
                e, score = error[model][period], scores[model][period]
                alarm = score > thresholds[model]
                dominant = np.square(e).argmax(1)
                all_flags = dict(flags, any_target_union=union,
                                 dominant_residual_target=by_target[np.arange(len(values)), dominant])
                for view, flag in all_flags.items():
                    triage.append(dict(model=model, period=period, support_view=view, **risk_row(alarm, flag)))
                    for start in range(0, len(e), WIDTH):
                        stop = start + WIDTH
                        windows.append(dict(model=model, period=period, support_view=view, window=start//WIDTH,
                            absolute_start=a+start, mean_score=float(score[start:stop].mean()),
                            **risk_row(alarm[start:stop], flag[start:stop])))
                for j, target in enumerate(targets):
                    for context in (f'exclude:{target}', 'non_target14'):
                        for stratum, mask in [('all', np.ones(len(e), dtype=bool)),
                                              ('supported', ~flags[context]), ('unsupported', flags[context])]:
                            count = int(mask.sum())
                            target_rows.append(dict(model=model, period=period, target=target, context=context,
                                stratum=stratum, points=count, fraction_of_full_period=count/len(e),
                                residual_bias=float(e[mask,j].mean()) if count else None,
                                residual_mse=float(np.square(e[mask,j]).mean()) if count else None,
                                pooled_alarm_fraction_in_stratum=float(alarm[mask].mean()) if count else None,
                                target_outside_fit_range=float(((values[mask,j] < minimum[j]) |
                                                               (values[mask,j] > maximum[j])).mean()) if count else None,
                                target_mean_minus_fit=float(values[mask,j].mean()-mean[j]) if count else None))
        tables = {'support_by_context.csv': support_rows, 'target_error_strata.csv': target_rows,
                  'triage.csv': triage, 'windows.csv': windows}
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(OUT / name, index=False)
        write(OUT / 'checks.json', checks)
        for group in ('source_sha256', 'input_sha256'):
            for name, digest in freeze[group].items():
                assert sha(ROOT / name) == digest, f'Changed during audit: {name}'
        write(OUT / 'manifest.json', dict(status='COMPLETED', fit_points=n, normal_only=True,
            residual_units='original fit-standardized units',
            new_predictor_fits=0, model_forward_calls=0, anomaly_threshold_updates=0,
            support_proxy_fitted=True, support_quantile=.99, support_regularizer=REG,
            periods=PERIODS, targets=targets, contexts={k:v.tolist() for k,v in contexts.items()},
            rows={k:len(v) for k,v in tables.items()}, input_sha256=freeze['input_sha256'],
            source_sha256=freeze['source_sha256'], source_commit=subprocess.check_output(
                ['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='status.json'},
            attack_data_used=False, train4_used=False, iid_inference=False, conformal_guarantee=False,
            python=sys.version, numpy=np.__version__, elapsed_seconds=time.perf_counter()-started))
        write(OUT / 'status.json', dict(status='COMPLETED', elapsed_seconds=time.perf_counter()-started))
        print(json.dumps({'status':'COMPLETED','rows':{k:len(v) for k,v in tables.items()},
                          'elapsed_seconds':time.perf_counter()-started}), flush=True)
    except Exception:
        write(OUT / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not disable integrity assertions with python -O.'
    main()
