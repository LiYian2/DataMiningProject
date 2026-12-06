"""Post-hoc normal-only attribution of the three frozen extra context channels.

Fit three single-channel Ridge arms; replay the existing zero/all3 anchors.
This is descriptive attribution, not candidate promotion or threshold rescue.
"""
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

import context_utility as cu

ROOT = cu.ROOT
SOURCE = ROOT / 'results/evidence_paths/context-utility-v1'
OUT = ROOT / 'results/evidence_paths/context-source-attribution-v1'
# Preserve the original slot order, including the zero-filled unused slots.
ARMS = {'zero': (), 'all3': (0, 1, 2), 'pressure': (0,), 'heater': (1,), 'temperature': (2,)}
ANCHORS = {'zero': 'zero', 'all3': 'real'}


def freeze():
    old = json.loads((SOURCE / 'manifest.json').read_text())
    assert json.loads((SOURCE / 'status.json').read_text())['status'] == 'COMPLETED'
    assert old['normal_only'] and not old['train4_used'] and not old['attack_data_used']
    assert old['extra_names'] == cu.EXTRA == ['DM-PWIT-03', 'DM-HT01-D', 'DM-TWIT-04']
    assert old['fit_segments'] == {k: list(v) for k, v in cu.FIT.items()}
    assert old['periods'] == {k: list(v) for k, v in cu.PERIODS.items()}
    assert old['fit_examples_per_arm'] == 389120 and old['discard_split_prefix'] == cu.SHIFT == 2048
    assert old['ridge_mean_loss_alpha'] == cu.ALPHA == .001 and old['inputs_per_target'] == 31
    frozen = {}
    for relative, expected in (old['sources'] | old['source_hashes']).items():
        assert cu.sha(ROOT / relative) == expected, f'Changed original input/source: {relative}'
        frozen[relative] = expected
        if relative in old['source_hashes']:
            destination = OUT / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
    files = [SOURCE / name for name in ('manifest.json', 'status.json', 'thresholds.json',
                                        'scalers.npz', 'indices.npz', 'fit_scalers.csv')]
    for original in ANCHORS.values():
        files.append(SOURCE / original / 'model.npz')
        files += [SOURCE / original / f'{period}_{kind}.npy'
                  for period in cu.PERIODS for kind in ('residuals', 'scores')]
    frozen.update({str(path.relative_to(ROOT)): cu.sha(path) for path in files})
    shutil.copyfile(Path(__file__), OUT / 'context_sources.py')
    cu.write_json(OUT / 'input_freeze.json', dict(input_sha256=frozen,
        source_sha256=cu.sha(Path(__file__)), arms={arm: [cu.EXTRA[j] for j in slots] for arm, slots in ARMS.items()}))
    return old, frozen


def exact(checks, name, actual, expected):
    passed = bool(np.array_equal(actual, expected))
    checks.append(dict(check=name, exact=True, passed=passed))
    assert passed, f'Exact replay failed: {name}'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started, checks = time.perf_counter(), []
    cu.write_json(OUT / 'status.json', dict(status='RUNNING'))
    try:
        old, frozen = freeze()
        base, extra, noise, names, targets, scales, alignment, sources = cu.read_normal(OUT)
        del noise  # None of these fixed arms uses random context.
        assert names == old['base_names'] and targets == old['target_names'] and alignment == old['alignment']
        assert all(digest == old['sources'][relative] for relative, digest in sources.items())
        with np.load(SOURCE / 'scalers.npz') as previous, np.load(OUT / 'scalers.npz') as current:
            assert set(previous.files) == set(current.files)
            for key in previous.files:
                exact(checks, 'shared_scaler_' + key, current[key], previous[key])
        indices = {name: np.arange(a + cu.SHIFT, b) for name, (_, a, b) in (cu.FIT | cu.PERIODS).items()}
        with np.load(SOURCE / 'indices.npz') as previous:
            assert set(indices) == set(previous.files)
            for name, index in indices.items():
                exact(checks, 'retained_rows_' + name, index, previous[name])
        np.savez(OUT / 'indices.npz', **indices)
        original_thresholds = json.loads((SOURCE / 'thresholds.json').read_text())
        channels, metrics, thresholds = [], [], {}
        for arm, slots in ARMS.items():
            folder = OUT / arm; folder.mkdir()
            masked = extra if arm in ANCHORS else {r: value.copy() for r, value in extra.items()}
            inactive = [j for j in range(3) if j not in slots]
            if arm not in ANCHORS:
                for value in masked.values():
                    value[:, inactive] = 0.0
            data, mode = (base, masked, {}), 'zero' if arm == 'zero' else 'real'
            if arm in ANCHORS:
                with np.load(SOURCE / ANCHORS[arm] / 'model.npz') as saved:
                    model = {key: saved[key].copy() for key in saved.files}
                model['mode'] = mode
            else:
                model = cu.fit_ridge(data, mode)
            assert int(model['fit_examples']) == 389120 and model['coefficient'].shape == (15, 31)
            exact(checks, arm + '_target_excluding_base_map', model['others'], cu.feature_maps()[0])
            assert np.array_equal(model['coefficient'][:, 28 + np.array(inactive, dtype=int)],
                                  np.zeros((15, len(inactive))))
            np.savez(folder / 'model.npz', **{key: value for key, value in model.items() if key != 'mode'})
            scores = {}
            for period, segment in cu.PERIODS.items():
                x, c = cu.segment_arrays(data, segment, mode)
                residual = x[:, :15] - cu.predict(x, c, model)
                scores[period] = np.square(residual).mean(1)
                if arm in ANCHORS:
                    original = SOURCE / ANCHORS[arm]
                    exact(checks, arm + '_' + period + '_residuals', residual, np.load(original / f'{period}_residuals.npy'))
                    exact(checks, arm + '_' + period + '_scores', scores[period], np.load(original / f'{period}_scores.npy'))
                np.save(folder / f'{period}_residuals.npy', residual)
                np.save(folder / f'{period}_scores.npy', scores[period])
                channels.extend(cu.channel_metrics(residual, scales, arm, period, 'aligned', targets))
                if period == 'validation1':
                    reference = cu.predict(x[:16], c[:16], model)
                    for j in range(15):
                        changed = x[:16].copy(); changed[:, j] += 7
                        exact(checks, f'{arm}_target{j}_excluded', cu.predict(changed, c[:16], model)[:, j], reference[:, j])
            threshold = float(np.quantile(np.r_[scores['calibration1'], scores['calibration2']], .99))
            if arm in ANCHORS:
                exact(checks, arm + '_frozen_threshold', threshold, original_thresholds[ANCHORS[arm]])
            thresholds[arm] = threshold
            for period, score in scores.items():
                metrics.append(dict(mode=arm, period=period, condition='aligned', **cu.alarm_metrics(score, threshold)))
            cu.write_json(OUT / 'checks.json', checks)
            print(json.dumps(dict(arm=arm, status='COMPLETED', threshold=threshold)), flush=True)
        pd.DataFrame(channels).to_csv(OUT / 'channel_metrics.csv', index=False)
        pd.DataFrame(metrics).to_csv(OUT / 'normal_metrics.csv', index=False)
        cu.write_json(OUT / 'thresholds.json', thresholds)
        for relative, digest in frozen.items():
            assert cu.sha(ROOT / relative) == digest, f'Input changed during attribution: {relative}'
        assert cu.sha(Path(__file__)) == cu.sha(OUT / 'context_sources.py')
        products = {str(p.relative_to(OUT)): cu.sha(p) for p in OUT.rglob('*') if p.is_file() and p.name != 'status.json'}
        cu.write_json(OUT / 'manifest.json', dict(input_sha256=frozen, source_sha256=cu.sha(Path(__file__)),
            artifact_sha256=products, python=sys.version, numpy=np.__version__, elapsed_seconds=time.perf_counter()-started,
            target_names=targets, base_names=names, extra_names=cu.EXTRA,
            arms={arm: [cu.EXTRA[j] for j in slots] for arm, slots in ARMS.items()},
            fit_segments=cu.FIT, periods=cu.PERIODS, discard_split_prefix=cu.SHIFT,
            fit_examples_per_arm=389120, inputs_per_target=31, nominal_parameters_per_arm=480,
            ridge_mean_loss_alpha=cu.ALPHA, new_ridge_fits=3, reused_fitted_anchors=ANCHORS,
            scalers='Exact array replay of the original shared retained-fit scalers; no arm-specific scaling.',
            calibration='Each arm pooled calibration1/2 q99, strict >, fixed for all periods; anchor thresholds exactly unchanged.',
            residual_sign='observation minus prediction', original_anchor_replay_exact=True,
            normal_only=True, train4_used=False, attack_data_used=False, candidate_promotion=False, threshold_rescue=False,
            existing_threshold_updates=0, parameter_grid=False,
            interpretation='Post-hoc normal conditional-prediction attribution only; all three single channels and both anchors reported.',
            limitations=['Single-channel gains need not sum to all3 gain because correlated contexts change the conditional fit.',
                'Same input width does not imply equal effective rank.',
                'A context label is not proof of independent sensing, physical causation, or anomaly-detection benefit.',
                'Development is the existing normal train3 segment, not train4 or an unseen test set.']))
        cu.write_json(OUT / 'status.json', dict(status='COMPLETED'))
    except Exception:
        cu.write_json(OUT / 'checks.json', checks)
        cu.write_json(OUT / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
