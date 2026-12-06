"""Use spare CPU capacity to audit completed 00/10 and references during fitting.

Calls the frozen analysis functions; no candidate gate, new inference or tuning.
The final four-cell analysis remains required and writes a different directory.
"""
import json
import pickle
from pathlib import Path
import shutil
import time
import traceback

import pandas as pd
import analyze


def main():
    out = analyze.BASE / 'interim-00-10-v1'
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    analyze.write_json(out / 'status.json', dict(status='RUNNING'))
    try:
        freeze = analyze.read_json(analyze.HERE / 'FREEZE.json')
        for relative, digest in freeze['source'].items():
            assert analyze.sha(analyze.ROOT / relative) == digest
        analyze.FOLDERS = {k: v for k, v in analyze.FOLDERS.items() if k not in ('01', '11')}
        for folder in analyze.FOLDERS.values():
            assert analyze.read_json(folder / 'status.json')['status'] == 'COMPLETED'
        targets = analyze.read_json(analyze.DATA / 'columns.json')['targets']
        with analyze.remember(analyze.DATA / 'scaler.pkl').open('rb') as stream:
            scales = pickle.load(stream).scale_[:15]
        normal, channels, pooled, _, _ = analyze.normals(targets, scales)
        specs = pd.DataFrame(analyze.read_json(analyze.ATLAS / 'case_specs.json'))
        cases, _ = analyze.synthetic(specs)
        normal.to_csv(out / 'normal.csv', index=False)
        pooled.to_csv(out / 'pooled_decomposition.csv', index=False)
        channels.to_csv(out / 'channel_decomposition.csv', index=False)
        analyze.aggregate(cases, ['model', 'case_type', 'pattern']).to_csv(out / 'shapes.csv', index=False)
        analyze.write_json(out / 'checks.json', analyze.CHECKS)
        shutil.copyfile(Path(__file__), out / 'interim.py')
        analyze.write_json(out / 'manifest.json', dict(source_sha256=analyze.sha(Path(__file__)),
            input_sha256=analyze.INPUTS, elapsed_seconds=time.perf_counter()-started,
            gate_evaluated=False, new_fits=0, forward_calls=0, attack_data_used=False, train4_used=False))
        analyze.write_json(out / 'status.json', dict(status='COMPLETED'))
        print(pooled[pooled.period == 'train3'].to_csv(index=False), flush=True)
    except Exception:
        analyze.write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
