"""Rebuild paired HAI normal inputs and fit-only scaling directly from six CSVs."""
import argparse
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import CONTRACT, HERE, ROOT, sha, snapshot, versions, write_json


def read_features(path, count):
    frame = pd.read_csv(path)
    assert frame.columns[0].lower() == 'timestamp' and frame.columns.is_unique
    stamp = pd.to_datetime(frame.pop(frame.columns[0]))
    assert stamp.is_unique and stamp.diff().dropna().eq(pd.Timedelta(seconds=1)).all()
    assert frame.shape[1] == count and np.isfinite(frame.to_numpy()).all()
    frame.index = pd.DatetimeIndex(stamp)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'status.json', {'status': 'RUNNING'})
    started = time.perf_counter()
    try:
        snapshot(out)
        hashes = {}
        raw, records = {}, []
        base = CONTRACT['targets'] + CONTRACT['existing_context']
        extra = CONTRACT['extra_context']
        for expected in CONTRACT['records']:
            r = expected['record']
            paths = [f'dataset/hai-23.05/hai-train{r}.csv',
                     f'dataset/haiend-23.05/end-train{r}.csv']
            for name in paths:
                hashes[name] = sha(args.root / name)
                assert hashes[name] == CONTRACT['raw_sha256'][name], f'Raw input differs: {name}'
            hai, end = [read_features(args.root / name, count)
                        for name, count in zip(paths, (86, 225))]
            index = hai.index.intersection(end.index, sort=False)
            assert index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
            description = dict(record=r, rows=len(index), start=str(index[0]), end=str(index[-1]))
            assert description == expected, (description, expected)
            # Intersection is recomputed, not supplied by a previous experiment's manifest.
            raw[r] = pd.concat([hai.loc[index, base], end.loc[index, extra]], axis=1)
            assert raw[r].shape[1] == 50 and raw[r].columns.is_unique
            records.append(description)
        fit = pd.concat([raw[r].iloc[:CONTRACT['splits']['fit'][1]] for r in (1, 2)])
        scaler = StandardScaler().fit(fit)
        assert len(fit) == 393216 and np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all()
        with (out / 'scaler.pkl').open('xb') as stream:
            pickle.dump(scaler, stream)
        np.savez(out / 'scaler_state.npz', mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_,
                 n_samples_seen=scaler.n_samples_seen_)
        write_json(out / 'columns.json', dict(all=base + extra, targets=CONTRACT['targets'], base=base, extra=extra))
        cache = {}
        for r, frame in raw.items():
            path = out / f'train{r}_real.npy'
            np.save(path, scaler.transform(frame).astype(np.float32))
            cache[path.name] = sha(path)
            assert cache[path.name] == CONTRACT['cache_sha256'][path.name], f'Prepared array differs: {path.name}'
        write_json(out / 'manifest.json', dict(records=records, raw_sha256=hashes, cache_sha256=cache,
            contract_sha256=sha(HERE / 'contract.json'), scaler_sha256=sha(out / 'scaler.pkl'),
            fit_points=len(fit), versions=versions(), elapsed_seconds=time.perf_counter() - started,
            historical_results_read=False, normal_only=True, train4_used=False, attack_data_used=False))
        write_json(out / 'status.json', {'status': 'COMPLETED'})
        print('Prepared and authenticated all three normal records from raw CSVs.', flush=True)
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
