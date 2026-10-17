"""CPU functional replay: saved residuals/scores + fixed labels -> attack metrics.

Reuse the frozen evaluator, including AP and per-event/partial-target retrieval.
This is the same implementation's replay, not independent model reproduction.
No raw features, train4, model weights, fitting, forward or recalibration is used.
For an immutable capsule, supply --root CAPSULE --out FRESH_OUTSIDE_DIRECTORY.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
HERE = Path(__file__).resolve().parent
CELLS = ('shared-zero', 'independent-zero', 'independent-real')
FORMS = ('time', 'frequency', 'joint')
TABLE_ROWS = {'metrics.csv': 18, 'events_and_localization.csv': 468,
              'localization_all13.csv': 9, 'localization_by_record.csv': 18}
RESULTS = (*TABLE_ROWS, 'label_audit.json')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    assert __debug__, 'Run without python -O: integrity assertions must be enabled.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parents[1])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / 'results/completion/mask-attacks-v1'
    out = (args.out or root / 'results/completion/attack-metric-replay-v1').resolve()
    assert not out.is_relative_to(source), 'Original evaluation is read-only.'
    assert not (root / 'BUNDLE_MANIFEST.json').exists() or not out.is_relative_to(root)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write(out / 'status.json', {'status': 'RUNNING'})
    try:
        assert read(source / 'status.json')['status'] == 'COMPLETED'
        original, frozen = read(source / 'manifest.json'), read(source / 'source_freeze.json')
        barrier = read(source / 'prediction_status.json')
        assert sha(source / 'source_freeze.json') == original['source_freeze_sha256']
        assert sha(source / 'source_inventory.json') == original['source_inventory_sha256']
        assert frozen['source_sha256'] == read(source / 'source_inventory.json')
        assert tuple(frozen['cells']) == CELLS and tuple(frozen['score_forms']) == FORMS
        assert frozen['labels_parsed'] is frozen['train4_used'] is False
        source_hashes = dict(frozen['source_sha256'])
        for relative, digest in source_hashes.items():
            assert sha(root / relative) == digest, f'Frozen source changed: {relative}'
        sys.path.insert(0, str(root / 'experiments/completion'))
        import mask_evaluate as evaluator
        assert evaluator.ROOT == evaluator.cf.ROOT == evaluator.old.ROOT == root
        assert tuple(evaluator.CELLS) == CELLS and tuple(evaluator.FORMS) == FORMS
        assert barrier['status'] == evaluator.BARRIER and barrier['labels_parsed'] is False
        predictions = barrier['prediction_sha256']
        expected = {f'{cell}_test{record}_residuals.npy' for cell in CELLS for record in (1, 2)}
        expected |= {f'{cell}-{form}_test{record}_scores.npy'
                     for cell in CELLS for form in FORMS for record in (1, 2)}
        assert set(predictions) == expected and len(predictions) == original['prediction_files'] == 24
        metadata = [evaluator.old.LABEL_DIRS[r] / 'labels.npy' for r in (1, 2)]
        metadata += [evaluator.old.ELIGIBILITY, evaluator.cf.CACHE / 'columns.json']
        package_inputs = {str(path.relative_to(root)): sha(path) for path in metadata}
        for relative, digest in package_inputs.items():
            assert digest == frozen['input_sha256'][relative], relative
        write(out / 'inputs_to_package.json', {'input_sha256': package_inputs,
            'scope': 'Four existing root-relative label/eligibility/column assets; copy bytes, no new data.'})
        inputs = {str((source / name).relative_to(root)): sha(source / name)
                  for name in ('status.json', 'manifest.json', 'source_freeze.json',
                               'source_inventory.json', 'prediction_status.json', *RESULTS)}
        inputs.update(package_inputs)
        for name, digest in predictions.items():
            assert sha(source / name) == digest, name
            inputs[str((source / name).relative_to(root))] = digest
        thresholds = frozen['thresholds']
        assert set(thresholds) == set(CELLS)
        for cell in CELLS:
            path = source / 'frozen_inputs' / cell / 'thresholds.json'
            digest = sha(path)
            assert digest == frozen['input_sha256'][f'results/completion/mask-v1/{cell}/thresholds.json']
            assert read(path) == thresholds[cell] and set(thresholds[cell]) == set(FORMS)
            inputs[str(path.relative_to(root))] = digest
        for name in ('replay_attack_metrics.py', 'replay_attack_metrics.sbatch'):
            path = root / 'experiments/completion' / name
            source_hashes[str(path.relative_to(root))] = sha(path)
            (out / 'source').mkdir(exist_ok=True)
            shutil.copyfile(path, out / 'source' / name)
        assert sha(Path(__file__).resolve()) == source_hashes['experiments/completion/replay_attack_metrics.py']
        write(out / 'input_sha256.json', inputs)
        write(out / 'source_sha256.json', source_hashes)
        # Only this owned temporary directory contains symlinks; it is removed even on failure.
        with tempfile.TemporaryDirectory(prefix='.attack-metric-replay-', dir=out.parent) as temporary:
            evaluator.OUT = Path(temporary)
            for name in (*predictions, 'prediction_status.json'):
                (evaluator.OUT / name).symlink_to(source / name)
            try:
                evaluator.evaluate_saved(thresholds, predictions, {})
            finally:
                for name in RESULTS:
                    if (evaluator.OUT / name).is_file():
                        shutil.copyfile(evaluator.OUT / name, out / name)
        comparisons = []
        for name in RESULTS:
            rows = len(list(csv.DictReader((out / name).open()))) if name in TABLE_ROWS else None
            assert rows == TABLE_ROWS.get(name), name
            comparisons.append(dict(file=name, rows=rows, exact=(out / name).read_bytes() == (source / name).read_bytes(),
                                    actual_sha256=sha(out / name), expected_sha256=sha(source / name)))
        write(out / 'comparison.json', {'all_exact': all(row['exact'] for row in comparisons), 'checks': comparisons})
        for relative, digest in inputs.items():
            assert sha(root / relative) == digest, f'Input changed during replay: {relative}'
        assert all(row['exact'] for row in comparisons), 'Byte mismatch; no tolerance or output adjustment.'
        assert not any(path.is_symlink() for path in out.rglob('*'))
        write(out / 'manifest.json', dict(completed_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.perf_counter() - started, cells=CELLS, score_forms=FORMS,
            prediction_arrays=24, output_rows=TABLE_ROWS, all_exact=True, input_files=len(inputs),
            versions={name: version(name) for name in ('numpy', 'pandas', 'scikit-learn', 'torch')},
            training_updates=0, threshold_updates=0, model_forwards=0, weights_loaded=False,
            raw_features_read=False, train4_used=False, source_root=str(root),
            scope='Same frozen implementation: residual/score-to-AP/event/retrieval functional replay; no independent model reproduction.'))
        write(out / 'status.json', {'status': 'COMPLETED'})
        print('Exact attack metric replay: four CSVs and label_audit.json.', flush=True)
    except Exception:
        write(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
