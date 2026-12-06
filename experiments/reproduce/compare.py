"""Optional post-run exact comparison; historical anchors are read only here."""
import argparse
import json
from pathlib import Path
import pickle
import traceback

import numpy as np
import pandas as pd
import torch

from common import PERIODS, sha, snapshot, state_digest, write_json


def check_array(rows, name, actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    same_shape = actual.shape == expected.shape
    same_dtype = actual.dtype == expected.dtype
    exact = same_shape and same_dtype and np.array_equal(actual, expected)
    difference = None
    if same_shape and actual.dtype.kind in 'fciu' and expected.dtype.kind in 'fciu':
        assert np.isfinite(actual).all() and np.isfinite(expected).all(), name
        difference = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)), initial=0))
    rows.append(dict(name=name, exact=exact, same_shape=same_shape, same_dtype=same_dtype,
                     maximum_absolute_difference=difference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'run', 'anchor-data', 'anchor-catch', 'anchor-baselines', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'status.json', {'status': 'RUNNING'})
    try:
        assert json.loads((args.run / 'status.json').read_text())['status'] == 'COMPLETED'
        snapshot(args.out)
        rows, hashes = [], {}
        def compare_file(name, first, second):
            hashes[str(first)] = sha(first)
            hashes[str(second)] = sha(second)
            check_array(rows, name, np.load(first, mmap_mode='r'), np.load(second, mmap_mode='r'))
        for r in (1, 2, 3):
            name = f'train{r}_real.npy'
            compare_file('data/' + name, args.data / name, args.anchor_data / name)
        scalers = []
        for folder in (args.data, args.anchor_data):
            with (folder / 'scaler.pkl').open('rb') as stream:
                scalers.append(pickle.load(stream))
            hashes[str(folder / 'scaler.pkl')] = sha(folder / 'scaler.pkl')
        for name in ('mean_', 'scale_', 'var_', 'n_samples_seen_', 'feature_names_in_'):
            check_array(rows, 'scaler/' + name, getattr(scalers[0], name), getattr(scalers[1], name))
        for model, anchor in (('catch', args.anchor_catch), ('baselines', args.anchor_baselines)):
            fresh = args.run / model
            for folder in (fresh, anchor):
                for name in ('thresholds.json', 'normal_scores.csv', 'channel_mse.csv', 'manifest.json'):
                    hashes[str(folder / name)] = sha(folder / name)
            for role, _, _, _ in PERIODS:
                prefix = 'pca_' if model == 'baselines' else ''
                name = f'{prefix}{role}_residuals.npy'
                compare_file(model + '/' + name, fresh / name, anchor / name)
                forms = ('pca-time', 'pca-frequency', 'pca-joint', 'if') if model == 'baselines' else ('time', 'frequency', 'joint')
                for form in forms:
                    name = f'{form}_{role}_scores.npy' if model == 'baselines' else f'{role}_{form}_scores.npy'
                    compare_file(model + '/' + name, fresh / name, anchor / name)
            first, second = [json.loads((folder / 'thresholds.json').read_text()) for folder in (fresh, anchor)]
            assert first.keys() == second.keys()
            for name in first:
                check_array(rows, model + '/threshold/' + name, first[name], second[name])
            for name, keys in (('normal_scores.csv', ['period', 'model']), ('channel_mse.csv', ['period', 'target'])):
                tables = [pd.read_csv(folder / name, float_precision='round_trip') for folder in (fresh, anchor)]
                if 'scoring' in tables[0]:
                    keys = keys + ['scoring']
                tables = [table.sort_values(keys).reset_index(drop=True) for table in tables]
                assert set(tables[0].columns) == set(tables[1].columns)
                for column in tables[0].columns:
                    check_array(rows, model + '/' + name + '/' + column, tables[0][column], tables[1][column])
        for name in ['training_windows.npy'] + [f'epoch{i}_order.npy' for i in range(1, 13)]:
            compare_file('catch/' + name, args.run / 'catch' / name, args.anchor_catch / name)
        histories = [pd.DataFrame(json.loads((folder / 'training.json').read_text()))
                     for folder in (args.run / 'catch', args.anchor_catch)]
        for folder in (args.run / 'catch', args.anchor_catch):
            for name in ('training.json', 'checkpoint.pt'):
                hashes[str(folder / name)] = sha(folder / name)
        # Runtime/elapsed columns are deliberately excluded; all optimization numerics are retained.
        for column in histories[0].columns:
            check_array(rows, 'training/' + column, histories[0][column], histories[1][column])
        states = [torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
                  for folder in (args.run / 'catch', args.anchor_catch)]
        assert list(states[0]) == list(states[1])
        state_hashes = [state_digest(state) for state in states]
        unequal = [name for name in states[0] if not torch.equal(states[0][name], states[1][name])]
        same_shape = all(states[0][n].shape == states[1][n].shape for n in states[0])
        same_dtype = all(states[0][n].dtype == states[1][n].dtype for n in states[0])
        rows.append(dict(name='catch/selected_checkpoint_tensor_contents',
                         exact=not unequal and same_shape and same_dtype and state_hashes[0] == state_hashes[1],
                         same_shape=same_shape, same_dtype=same_dtype))
        baseline_models = []
        for folder in (args.run / 'baselines', args.anchor_baselines):
            with (folder / 'models.pkl').open('rb') as stream:
                baseline_models.append(pickle.load(stream))
            hashes[str(folder / 'models.pkl')] = sha(folder / 'models.pkl')
        for name in ('mean_', 'components_', 'explained_variance_', 'explained_variance_ratio_', 'singular_values_'):
            check_array(rows, 'pca/' + name, *(getattr(models['pca'], name) for models in baseline_models))
        forests = [models['if'] for models in baseline_models]
        assert len(forests[0].estimators_) == len(forests[1].estimators_) == 100
        check_array(rows, 'if/offset', forests[0].offset_, forests[1].offset_)
        for name in ('max_samples_', 'n_features_in_', '_seeds'):
            check_array(rows, 'if/' + name, *(getattr(forest, name) for forest in forests))
        check_array(rows, 'if/tree_feature_order', *(np.stack(forest.estimators_features_) for forest in forests))
        for j, (first, second) in enumerate(zip(forests[0].estimators_, forests[1].estimators_)):
            for name in ('nodes', 'values'):
                check_array(rows, f'if/tree{j}/{name}', first.tree_.__getstate__()[name], second.tree_.__getstate__()[name])
        write_json(args.out / 'comparison.json', dict(all_exact=all(row['exact'] for row in rows), checks=rows,
            selected_state_sha256=dict(fresh=state_hashes[0], anchor=state_hashes[1]),
            unequal_checkpoint_tensors=unequal, normal_only=True, attack_data_used=False, train4_used=False,
            note='Exact equality is reported, not assumed. No tolerance or metric was adjusted.'))
        write_json(args.out / 'input_sha256.json', hashes)
        write_json(args.out / 'status.json', {'status': 'COMPLETED'})
        print('Exact checks:', sum(row['exact'] for row in rows), '/', len(rows), flush=True)
    except Exception:
        write_json(args.out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
