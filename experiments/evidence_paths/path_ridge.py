"""Strong simple target-excluding baseline on the original CATCH data contract."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'results/relations/normal-data-2021'
ATLAS = ROOT / 'results/observability/hai-cpu-v1'
FIT_END, ALPHA = 196608, .001
PERIODS = {f'{role}{r}': (r, a, b)
           for role, a, b in [('validation', 198656, 231424),
                             ('calibration', 233472, 266240)] for r in (1, 2)}
PERIODS['train3'] = (3, 0, 124928)
MODEL = 'loo29-ridge'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_observability():
    path = ROOT / 'experiments/observability/common.py'
    spec = importlib.util.spec_from_file_location('path_ridge_observability', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit(real, fit_end=FIT_END):
    sx, sxx, n = np.zeros(29), np.zeros((29, 29)), 0
    for r in (1, 2):
        for start in range(0, fit_end, 16384):
            x = np.asarray(real[r][start:min(start + 16384, fit_end), :29], dtype=np.float64)
            sx += x.sum(0); sxx += x.T @ x; n += len(x)
    assert n == 2 * fit_end
    mean = sx / n
    covariance = sxx / n - np.outer(mean, mean)
    coefficient = np.zeros((29, 15))
    for j in range(15):
        other = np.arange(29) != j
        coefficient[other, j] = np.linalg.solve(covariance[np.ix_(other, other)] + ALPHA * np.eye(28),
                                                covariance[other, j])
    intercept = mean[:15] - mean @ coefficient
    assert np.array_equal(np.diag(coefficient[:15]), np.zeros(15))
    assert np.isfinite(coefficient).all() and np.isfinite(intercept).all()
    return dict(coefficient=coefficient, intercept=intercept, fit_examples=n)


def predict(x, model):
    values = np.asarray(x[:, :29], dtype=np.float64)
    return values @ model['coefficient'] + model['intercept']


def residuals(x, model):
    result = np.asarray(x[:, :15], dtype=np.float64) - predict(x, model)
    assert np.isfinite(result).all()
    return result


def check_exclusion(x, model):
    reference = predict(x, model)
    for j in range(15):
        changed = x.copy(); changed[:, j] += 7
        assert np.array_equal(predict(changed, model)[:, j], reference[:, j])
    return True


def response_metrics(error, clean, delta, spec, history):
    difference = error - clean
    denominator = float(np.square(delta).sum())
    assert denominator > 0
    support = np.any(delta != 0, axis=0)
    total = float(np.square(difference).sum())
    selected = spec['channel']
    support_energy = float(np.square(difference[:, support]).sum())
    spillover = float(np.square(difference[:, ~support]).sum())
    row = dict(case_id=spec['case_id'], model=MODEL,
               event_response_energy_ratio=total / denominator,
               perturbed_support_response_energy_ratio=support_energy / denominator,
               unperturbed_spillover_response_energy_ratio=spillover / denominator,
               perturbed_support_channels=int(support.sum()),
               selected_target_response_energy_ratio=float(np.square(difference[:, selected]).sum() / denominator)
               if selected is not None else None,
               selected_response_minus_input_max_abs=float(np.max(np.abs(difference[:, selected] - delta[:, selected])))
               if selected is not None else None,
               interior132_response_energy_ratio=None)
    assert abs(total - support_energy - spillover) <= 1e-10 * max(1, total)
    if len(delta) > history:
        inside_denominator = float(np.square(delta[history:]).sum())
        row['interior132_response_energy_ratio'] = float(np.square(difference[history:]).sum() / inside_denominator)
    return row


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write_json(out / 'status.json', dict(status='RUNNING'))
    try:
        oc = load_observability()
        assert oc.WIDTH == 2048 and oc.HISTORY == 132
        assert json.loads((DATA / 'status.json').read_text())['status'] == 'COMPLETED'
        assert json.loads((ATLAS / 'status.json').read_text())['status'] == 'COMPLETED'
        source_paths = [HERE / 'path_ridge.py', HERE / 'RIDGE_PROTOCOL.md',
                        ROOT / 'experiments/observability/common.py']
        source_hashes = {}
        for source in source_paths:
            rel = source.relative_to(ROOT); destination = out / 'source' / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes()); source_hashes[str(rel)] = sha(source)
        columns = json.loads((DATA / 'columns.json').read_text())
        targets = columns['targets']; names = columns['base']
        assert len(targets) == 15 and len(names) == 29 and names[:15] == targets
        real = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        assert len(real[3]) // oc.WIDTH * oc.WIDTH == PERIODS['train3'][2]
        assert all((b - a) % oc.WIDTH == 0 for _, a, b in PERIODS.values())
        for r, x in real.items():
            assert np.isfinite(x[:, :29]).all(), r
        data_hashes = {str(p.relative_to(ROOT)): sha(p) for p in
                      [DATA / 'columns.json', DATA / 'manifest.json', DATA / 'scaler.pkl',
                       ATLAS / 'case_specs.json', ATLAS / 'directions.npz'] +
                      [DATA / f'train{r}_real.npy' for r in (1, 2, 3)]}
        model = fit(real)
        check_exclusion(np.array(real[1][:16], copy=True), model)
        np.savez(out / 'model.npz', **model)
        normal, channel_rows = {}, []
        for name, (r, a, b) in PERIODS.items():
            error = np.concatenate([residuals(real[r][start:min(start + 8192, b)], model)
                                    for start in range(a, b, 8192)])
            normal[name] = np.square(error).mean(1)
            np.save(out / f'{name}_residuals.npy', error)
            np.save(out / f'{name}_scores.npy', normal[name])
            mse, bias = np.square(error).mean(0), error.mean(0)
            channel_rows.extend(dict(model=MODEL, period=name, target=target, points=len(error),
                                     normalized_mse=float(mse[j]), normalized_mean_bias=float(bias[j]),
                                     residual_variance=float(max(0, mse[j] - bias[j] ** 2)))
                                for j, target in enumerate(targets))
        threshold = float(np.quantile(np.concatenate([normal[f'calibration{r}'] for r in (1, 2)]), .99))
        normal_rows = [dict(model=MODEL, period=name, points=len(score), threshold=threshold,
                            mean_score=float(score.mean()), normal_fpr=float((score > threshold).mean()))
                       for name, score in normal.items()]
        pd.DataFrame(normal_rows).to_csv(out / 'normal.csv', index=False)
        pd.DataFrame(channel_rows).to_csv(out / 'channel_metrics.csv', index=False)
        write_json(out / 'thresholds.json', dict(time=threshold, score='mean15_squared_residual'))

        specs = json.loads((ATLAS / 'case_specs.json').read_text())
        vectors = dict(np.load(ATLAS / 'directions.npz'))
        assert len(specs) == 680 and [s['case_id'] for s in specs] == list(range(680))
        assert all(s['record'] == 3 for s in specs)
        (out / 'case_specs.json').write_bytes((ATLAS / 'case_specs.json').read_bytes())
        (out / 'directions.npz').write_bytes((ATLAS / 'directions.npz').read_bytes())
        data = dict(arrays={r: values[:, :15] for r, values in real.items()})
        cases, responses, summaries = [], [], []
        max_length = max(s['duration'] for s in specs) + oc.HISTORY
        curves = np.zeros((len(specs), max_length), dtype=np.float64)
        baseline_curves = np.zeros_like(curves)
        curve_lengths = np.zeros(len(specs), dtype=np.int64)
        event_energy = np.zeros((len(specs), 15), dtype=np.float64)
        baseline_event_energy = np.zeros_like(event_energy)
        cached = {}
        for spec in specs:
            clean15, changed15, a, b = oc.changed_window(data, spec, vectors)
            start = spec['absolute_start']
            clean = np.array(real[3][start - oc.HISTORY:start + oc.WIDTH], dtype=np.float32, order='C')
            assert np.array_equal(clean[:, :15], clean15)
            clean[:, 29:] = 0
            changed = clean.copy(); changed[:, :15] = changed15
            key = spec['window']
            if key not in cached:
                cached[key] = residuals(clean, model)
            baseline = cached[key][a:b + oc.HISTORY]
            error = residuals(changed, model)[a:b + oc.HISTORY]
            assert len(error) == spec['duration'] + oc.HISTORY
            energy = np.square(error); score = energy.mean(1)
            clean_score = np.square(baseline).mean(1)
            cases.extend(oc.case_metrics({MODEL: score}, {MODEL: energy}, {MODEL: clean_score},
                                         {MODEL: threshold}, spec, spec['duration']))
            delta = changed15[a:b].astype(np.float64) - clean15[a:b].astype(np.float64)
            responses.append(response_metrics(error[:spec['duration']], baseline[:spec['duration']],
                                               delta, spec, oc.HISTORY))
            # Keep event+post-tail score curves and all15 localization energies.
            cid = spec['case_id']
            curves[cid, :len(score)] = score; baseline_curves[cid, :len(score)] = clean_score
            curve_lengths[cid] = len(score)
            event_energy[cid] = energy[:spec['duration']].mean(0)
            baseline_event_energy[cid] = np.square(baseline[:spec['duration']]).mean(0)
            summaries.append(dict(case_id=spec['case_id'], peak_score=float(score.max()),
                                  event_mean_score=float(score[:spec['duration']].mean()),
                                  baseline_event_mean_score=float(clean_score[:spec['duration']].mean())))
            if spec['case_id'] % 100 == 0:
                print(json.dumps(dict(case=spec['case_id'], total=len(specs))), flush=True)
        pd.DataFrame(cases).to_csv(out / 'cases.csv', index=False)
        pd.DataFrame(responses).to_csv(out / 'actual_response.csv', index=False)
        pd.DataFrame(summaries).to_csv(out / 'case_score_summary.csv', index=False)
        np.savez_compressed(out / 'case_curves.npz', scores=curves, baseline_scores=baseline_curves,
                            valid_lengths=curve_lengths, event_mean_channel_energy=event_energy,
                            baseline_event_mean_channel_energy=baseline_event_energy)
        check = dict(self_coefficient_exactly_zero=True, prediction_target_exclusion_exact=True,
                     original_float32_inputs=True, original_scaler_reused=True,
                     cases=680, normal_periods=5, train4_used=False, attack_data_used=False)
        write_json(out / 'checks.json', check)
        write_json(out / 'manifest.json', dict(model=MODEL, fit_examples=model['fit_examples'],
                   fit_segments={str(r): [0, FIT_END] for r in (1, 2)}, periods=PERIODS,
                   target_names=targets, input_names=names, nominal_parameters=435,
                   ridge_mean_loss_alpha=ALPHA, input_dtype='float32', fit_arithmetic='float64',
                   scaler_refit=False, normal_only=True, train4_used=False, attack_data_used=False,
                   source_hashes=source_hashes, data_hashes=data_hashes, python=sys.version,
                   numpy=np.__version__, elapsed_seconds=time.perf_counter() - started,
                   limitations=['Current other targets are observed; this is a contemporaneous predictor.',
                                'Matched fit region/scaler, not matched parameters/compute/window weighting to CATCH.',
                                'Indirect target information may exist in other physical/controller channels.',
                                'Coordinated probes have no unique localizable target; all680 cases retained.']))
        write_json(out / 'status.json', dict(status='COMPLETED', elapsed_seconds=time.perf_counter() - started))
    except Exception:
        write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/evidence_paths/path-ridge-v1')
    args = parser.parse_args()
    main(args.output)
