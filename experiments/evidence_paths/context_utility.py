"""Normal-only, fixed-target test of three additional HAIEnd observations.

Five Ridge arms share target rows, 31 inputs per target, and .001 mean-loss
regularization. Each target's own current value is excluded, including from the
copy arm. No attack file or train4 is opened. See CONTEXT_PROTOCOL.md.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED, SHIFT, ALPHA = 2021, 2048, .001
EXTRA = ['DM-PWIT-03', 'DM-HT01-D', 'DM-TWIT-04']
MODES = ['zero', 'real', 'copy', 'noise', 'stale']
FIT = {f'fit{r}': (r, 0, 196608) for r in (1, 2)}
PERIODS = {f'{role}{r}': (r, a, b)
           for role, a, b in [('validation', 198656, 231424),
                             ('calibration', 233472, 266240)] for r in (1, 2)}
PERIODS['development'] = (3, 0, 124928)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_reader():
    # The historical relations module imports its own context helpers. A unique
    # module name avoids colliding with another experiment's common.py.
    path = ROOT / 'experiments/relations/common.py'
    spec = importlib.util.spec_from_file_location('context_utility_relations', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.paired_normal


def feature_maps():
    others = np.array([[k for k in range(29) if k != j] for j in range(15)])
    copies = np.array([[(j + k) % 15 for k in (1, 2, 3)] for j in range(15)])
    assert all(j not in copies[j] and j not in others[j] for j in range(15))
    return others, copies


def preflight():
    others, copies = feature_maps()
    fixture = np.arange((SHIFT + 8) * 3).reshape(SHIFT + 8, 3)
    assert np.array_equal(np.roll(fixture, SHIFT, axis=0)[SHIFT:], fixture[:-SHIFT])
    # Changing j cannot alter any of j's allowed base or copy inputs.
    x = np.arange(4 * 29, dtype=float).reshape(4, 29)
    for j in range(15):
        changed = x.copy(); changed[:, j] += 7
        assert np.array_equal(x[:, others[j]], changed[:, others[j]])
        assert np.array_equal(x[:, copies[j]], changed[:, copies[j]])
    return dict(target_excluded=True, copy_excludes_target=True,
                stale_retained_rows_use_past_only=True)


def read_normal(out):
    source = ROOT / 'results/relations/normal-data-2021'
    assert json.loads((source / 'status.json').read_text())['status'] == 'COMPLETED'
    columns = json.loads((source / 'columns.json').read_text())
    base_names, targets = columns['base'], columns['targets']
    assert len(base_names) == 29 and len(targets) == 15 and base_names[:15] == targets
    paired_normal = load_reader()
    base, extra, alignment, sources = {}, {}, [], {}
    for r in (1, 2, 3):
        hai, end = paired_normal(r)
        assert hai.index.equals(end.index) and hai.index.is_unique
        assert hai.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all(), 'Expected aligned 1 Hz data'
        base[r] = hai[base_names].to_numpy(dtype=np.float64)
        extra[r] = end[EXTRA].to_numpy(dtype=np.float64)
        assert np.isfinite(base[r]).all() and np.isfinite(extra[r]).all()
        alignment.append(dict(record=r, rows=len(hai), start=str(hai.index[0]),
                              end=str(hai.index[-1])))
        for path in [ROOT / f'dataset/hai-23.05/hai-train{r}.csv',
                     ROOT / f'dataset/haiend-23.05/end-train{r}.csv']:
            sources[str(path.relative_to(ROOT))] = sha(path)
        del hai, end
    assert alignment[0]['end'] < alignment[1]['start']
    assert alignment[1]['end'] < alignment[2]['start']

    # All fitted statistics use only the common retained fit target rows. The
    # real/stale arms share this scaler, so alignment is their only difference.
    bs, es = StandardScaler(), StandardScaler()
    for r, a, b in FIT.values():
        bs.partial_fit(base[r][a + SHIFT:b]); es.partial_fit(extra[r][a + SHIFT:b])
    for r in (1, 2, 3):
        base[r] = bs.transform(base[r]); extra[r] = es.transform(extra[r])
    np.savez(out / 'scalers.npz', base_mean=bs.mean_, base_scale=bs.scale_,
             base_var=bs.var_, extra_mean=es.mean_, extra_scale=es.scale_, extra_var=es.var_)
    pd.DataFrame(dict(channel=base_names + EXTRA,
                      mean=np.r_[bs.mean_, es.mean_],
                      scale=np.r_[bs.scale_, es.scale_],
                      raw_std=np.sqrt(np.r_[bs.var_, es.var_]))).to_csv(out / 'fit_scalers.csv', index=False)
    noise = {r: np.random.default_rng(SEED + r * 10000).standard_normal((len(base[r]), 3))
             for r in (1, 2, 3)}
    return base, extra, noise, base_names, targets, bs.scale_[:15], alignment, sources


def segment_arrays(data, segment, mode):
    base, extra, noise = data
    r, a, b = segment
    assert 0 <= a < a + SHIFT < b <= len(base[r])
    x = base[r][a + SHIFT:b]
    if mode == 'real':
        c = extra[r][a + SHIFT:b]
    elif mode == 'stale':
        # Exactly roll(split, +2048)[2048:], without materializing wrapped rows.
        c = extra[r][a:b - SHIFT]
    elif mode == 'noise':
        c = noise[r][a + SHIFT:b]
    else:
        # copy uses target-specific columns of x below; zero uses these zeros.
        c = np.zeros((len(x), 3), dtype=np.float64)
    return x, c


def fit_ridge(data, mode):
    sx, sxx, n = np.zeros(32), np.zeros((32, 32)), 0
    for segment in FIT.values():
        x, c = segment_arrays(data, segment, mode)
        for start in range(0, len(x), 16384):
            z = np.concatenate((x[start:start + 16384], c[start:start + 16384]), axis=1)
            sx += z.sum(0); sxx += z.T @ z; n += len(z)
    assert n == sum(b - a - SHIFT for _, a, b in FIT.values())
    mean = sx / n
    covariance = sxx / n - np.outer(mean, mean)
    others, copies = feature_maps()
    coefficient, intercept = np.zeros((15, 31)), np.zeros(15)
    for j in range(15):
        extras = copies[j] if mode == 'copy' else np.arange(29, 32)
        indices = np.r_[others[j], extras]
        coefficient[j] = np.linalg.solve(covariance[np.ix_(indices, indices)] + ALPHA * np.eye(31),
                                          covariance[indices, j])
        intercept[j] = mean[j] - mean[indices] @ coefficient[j]
    assert np.isfinite(coefficient).all() and np.isfinite(intercept).all()
    return dict(coefficient=coefficient, intercept=intercept, others=others,
                copies=copies, fit_examples=n, mode=mode)


def predict(x, c, model, permutation=None):
    # Separate the duplicated branch for permutation diagnostics: the base
    # remains fixed even when its duplicate inputs are desynchronized.
    base_weight = np.zeros((29, 15))
    for j in range(15):
        base_weight[model['others'][j], j] = model['coefficient'][j, :28]
    assert np.array_equal(np.diag(base_weight[:15]), np.zeros(15))
    prediction = x @ base_weight + model['intercept']
    if model['mode'] == 'copy':
        copy_source = x if permutation is None else x[permutation]
        for j in range(15):
            prediction[:, j] += copy_source[:, model['copies'][j]] @ model['coefficient'][j, 28:]
    else:
        context = c if permutation is None else c[permutation]
        prediction += context @ model['coefficient'][:, 28:].T
    assert np.isfinite(prediction).all()
    return prediction


def channel_metrics(residual, scales, mode, period, condition, targets):
    mse = np.square(residual).mean(0); bias = residual.mean(0)
    return [dict(mode=mode, period=period, condition=condition, target=target,
                 points=len(residual), normalized_mse=float(mse[j]),
                 normalized_mean_bias=float(bias[j]),
                 residual_variance=float(max(0, mse[j] - bias[j] ** 2)),
                 raw_mse=float(mse[j] * scales[j] ** 2),
                 raw_mean_bias=float(bias[j] * scales[j])) for j, target in enumerate(targets)]


def alarm_metrics(scores, threshold):
    alarms = scores > threshold
    boundaries = np.diff(np.r_[False, alarms, False].astype(np.int8))
    lengths = np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)
    return dict(points=len(scores), mean_score=float(scores.mean()),
                median_score=float(np.median(scores)), q99_score=float(np.quantile(scores, .99)),
                threshold=float(threshold), fpr=float(alarms.mean()),
                alarm_runs=int(len(lengths)), maximum_alarm_run=int(lengths.max()) if len(lengths) else 0)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write_json(out / 'status.json', dict(status='RUNNING', pid=os.getpid()))
    try:
        checks = preflight()
        dependency_paths = [HERE / 'context_utility.py', HERE / 'CONTEXT_PROTOCOL.md',
                            ROOT / 'experiments/relations/common.py',
                            ROOT / 'experiments/context/audit_normal.py',
                            ROOT / 'experiments/context/tracking_common.py']
        source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in dependency_paths}
        for path in dependency_paths:
            dest = out / 'source' / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(path.read_bytes())
        base, extra, noise, names, targets, scales, alignment, sources = read_normal(out)
        for path in [ROOT / 'results/relations/normal-data-2021/columns.json',
                     ROOT / 'results/relations/normal-data-2021/manifest.json',
                     ROOT / 'results/context/conditional-pilot-2021/manifest.json',
                     ROOT / 'results/context/train3-confirmation-2021/manifest.json']:
            sources[str(path.relative_to(ROOT))] = sha(path)
        data = (base, extra, noise)
        indices = {name: np.arange(a + SHIFT, b) for name, (_, a, b) in (FIT | PERIODS).items()}
        np.savez(out / 'indices.npz', **indices)
        permutations = {name: np.random.default_rng(SEED + 500000 + i).permutation(len(indices[name]))
                        for i, name in enumerate(PERIODS)}
        np.savez(out / 'context_permutations.npz', **permutations)
        rows, channels, sensitivities, thresholds = [], [], [], {}
        for mode in MODES:
            mode_out = out / mode; mode_out.mkdir()
            model = fit_ridge(data, mode)
            assert model['fit_examples'] == 2 * (196608 - SHIFT)
            np.savez(mode_out / 'model.npz', **{k: v for k, v in model.items() if k != 'mode'})
            normal, permuted = {}, {}
            for period, segment in PERIODS.items():
                x, c = segment_arrays(data, segment, mode)
                prediction = predict(x, c, model)
                changed = predict(x, c, model, permutations[period])
                residual, perm_residual = x[:, :15] - prediction, x[:, :15] - changed
                normal[period] = np.square(residual).mean(1)
                permuted[period] = np.square(perm_residual).mean(1)
                np.save(mode_out / f'{period}_residuals.npy', residual)
                np.save(mode_out / f'{period}_scores.npy', normal[period])
                np.save(mode_out / f'{period}_permuted_scores.npy', permuted[period])
                channels.extend(channel_metrics(residual, scales, mode, period, 'aligned', targets))
                channels.extend(channel_metrics(perm_residual, scales, mode, period, 'context_permuted', targets))
                sensitivities.append(dict(mode=mode, period=period,
                                          prediction_change_rms=float(np.sqrt(np.square(changed - prediction).mean())),
                                          maximum_prediction_change=float(np.max(np.abs(changed - prediction))),
                                          mean_score_change=float((permuted[period] - normal[period]).mean())))
                if mode == 'zero':
                    assert np.array_equal(prediction, changed)
                # Test exact target exclusion with the fitted predictor too.
                reference = predict(x[:16], c[:16], model)
                for j in range(15):
                    trial = x[:16].copy(); trial[:, j] += 7
                    assert np.array_equal(predict(trial, c[:16], model)[:, j], reference[:, j])
            threshold = float(np.quantile(np.concatenate([normal[f'calibration{r}'] for r in (1, 2)]), .99))
            thresholds[mode] = threshold
            for period in PERIODS:
                for condition, scores in [('aligned', normal[period]), ('context_permuted', permuted[period])]:
                    rows.append(dict(mode=mode, period=period, condition=condition, **alarm_metrics(scores, threshold)))
            print(json.dumps(dict(mode=mode, status='COMPLETED', threshold=threshold,
                                  elapsed_seconds=time.perf_counter() - started)), flush=True)
        pd.DataFrame(rows).to_csv(out / 'normal_metrics.csv', index=False)
        pd.DataFrame(channels).to_csv(out / 'channel_metrics.csv', index=False)
        pd.DataFrame(sensitivities).to_csv(out / 'context_permutation_sensitivity.csv', index=False)
        write_json(out / 'thresholds.json', thresholds)
        write_json(out / 'checks.json', checks | dict(fitted_target_exclusion_exact=True,
                                                     zero_permutation_invariant_exact=True))
        write_json(out / 'manifest.json', dict(normal_only=True, train4_used=False, attack_data_used=False,
                   target_names=targets, base_names=names, extra_names=EXTRA, modes=MODES,
                   copy_target_indices=feature_maps()[1].tolist(), fit_segments=FIT, periods=PERIODS,
                   discard_split_prefix=SHIFT, inputs_per_target=31, nominal_parameters_per_arm=480,
                   fit_examples_per_arm=2 * (196608 - SHIFT), ridge_mean_loss_alpha=ALPHA,
                   scaler_fit_rows='same retained fit1/fit2 target rows; shared across arms',
                   calibration='pooled aligned calibration1/2, q99, strict >; unchanged for permutation',
                   permutation='one saved row permutation per period, shared across arms; three columns jointly',
                   alignment=alignment, sources=sources, source_hashes=source_hashes,
                   python=sys.version, numpy=np.__version__, elapsed_seconds=time.perf_counter() - started,
                   limitations=['Only current-value normal prediction; no anomaly-detection improvement claim.',
                                'Same nominal parameters do not imply same effective rank.',
                                'Permutation sensitivity is not evidence of useful or causal information.',
                                'Copy columns are recomputed from current visible base; none copies its target.']))
        write_json(out / 'status.json', dict(status='COMPLETED', elapsed_seconds=time.perf_counter() - started))
    except Exception:
        write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/evidence_paths/context-utility-v1')
    parser.add_argument('--check-only', action='store_true', help='Run tiny semantic fixtures without dataset access')
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps(preflight()))
    else:
        run(args.output)
