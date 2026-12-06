"""Replay two packaged summaries and saved-prediction metrics on CPU.

Run after package.py, using the project's locked .venv. Output is a fresh
directory outside the immutable evidence bundle. No raw data, model weights,
fitting, or inference are used. The metric stage reads saved residuals and labels.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def output_checks(original, replay, expected):
    rows = []
    for name, digest in expected.items():
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        assert relative.suffix in ('.csv', '.json', '.md')
        saved, actual = original / relative, replay / relative
        saved_digest, actual_digest = sha(saved), sha(actual)
        rows.append(dict(file=name, expected_sha256=digest, original_sha256=saved_digest,
            replay_sha256=actual_digest, original_bytes=saved.stat().st_size,
            replay_bytes=actual.stat().st_size,
            byte_equal=saved_digest == actual_digest == digest and saved.stat().st_size == actual.stat().st_size))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'results/completion-package-v1/catch-completion')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/completion-replay-v1')
    args = parser.parse_args()
    assert __debug__, 'Run without python -O.'
    bundle, out = args.bundle.resolve(), args.out.resolve()
    assert bundle.is_dir() and not out.is_relative_to(bundle) and not bundle.is_relative_to(out)
    python = ROOT / '.venv/bin/python'
    assert python.is_file() and Path(sys.prefix).resolve() == (ROOT / '.venv').resolve(), 'Use the locked project .venv.'
    assert sha(ROOT / 'uv.lock') == sha(bundle / 'uv.lock'), 'Current lock differs from the packaged lock.'
    assert sha(ROOT / 'pyproject.toml') == sha(bundle / 'pyproject.toml')
    expected_versions = json.loads((bundle / 'results/reproduce/hai-normal-2021-v1/artifacts/run/manifest.json').read_text())['versions']
    versions = {name: platform.python_version() if name == 'python' else version(name) for name in expected_versions}
    assert versions == expected_versions, 'Runtime versions differ from the completed clean run.'
    out.mkdir(parents=True, exist_ok=False)
    started, commands, rows, errors = time.perf_counter(), [], [], []
    write_json(out / 'status.json', dict(status='RUNNING'))
    (out / 'source').mkdir()
    for name in ('replay_summaries.py', 'replay_summaries.sbatch'):
        shutil.copyfile(HERE / name, out / 'source' / name)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    environment.pop('PYTHONPATH', None)
    manifest_hash = sha(bundle / 'BUNDLE_MANIFEST.json')
    before = after = None
    unchanged = False

    def run(label, script, *arguments):
        command = [str(python), '-B', str(script), *map(str, arguments)]
        entry = dict(label=label, command=command, cwd=str(bundle), started_utc=datetime.now(timezone.utc).isoformat())
        commands.append(entry)
        write_json(out / 'commands.json', commands)
        result = subprocess.run(command, cwd=bundle, env=environment, capture_output=True, text=True)
        (out / f'{label}.stdout.txt').write_text(result.stdout)
        (out / f'{label}.stderr.txt').write_text(result.stderr)
        entry.update(returncode=result.returncode, finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / 'commands.json', commands)
        assert result.returncode == 0, f'{label} failed; see its preserved stdout/stderr.'
        return result.stdout

    try:
        verifier = bundle / 'experiments/completion/verify_bundle.py'
        before = json.loads(run('verify-before', verifier, bundle))
        write_json(out / 'verify_before.json', before)
        for name in ('mask', 'loop'):
            original = bundle / f'results/completion/{name}-summary-v1'
            target = out / f'{name}-summary-v1'
            expected = json.loads((original / 'manifest.json').read_text())
            run(name + '-replay', bundle / f'experiments/completion/{name}_summary.py',
                '--root', bundle, '--out', target)
            actual = json.loads((target / 'manifest.json').read_text())
            assert json.loads((target / 'status.json').read_text())['status'] == 'COMPLETED'
            assert actual['input_sha256'] == expected['input_sha256']
            assert actual['source_sha256'] == expected['source_sha256']
            assert actual['rows'] == expected['rows']
            assert set(actual['output_sha256']) == set(expected['output_sha256'])
            if name == 'loop':
                assert 'RESULTS.md' in expected['output_sha256']
            checks = output_checks(original, target, expected['output_sha256'])
            rows.extend(dict(summary=name, **row) for row in checks)
            write_json(out / 'output_checks.json', rows)
            # Compare actual bytes, not just a newly generated manifest's claims.
            assert all(row['replay_sha256'] == actual['output_sha256'][row['file']] for row in checks)
        original = bundle / 'results/completion/mask-attacks-v1'
        target = out / 'attack-metrics-v1'
        run('attack-metrics-replay', bundle / 'experiments/completion/replay_attack_metrics.py',
            '--root', bundle, '--out', target)
        metric = json.loads((target / 'comparison.json').read_text())
        assert metric['all_exact'] and len(metric['checks']) == 5
        assert json.loads((target / 'status.json').read_text())['status'] == 'COMPLETED'
        expected = {row['file']: row['expected_sha256'] for row in metric['checks']}
        rows.extend(dict(summary='attack-metrics', **row) for row in output_checks(original, target, expected))
        write_json(out / 'output_checks.json', rows)
        assert rows and all(row['byte_equal'] for row in rows), 'Output bytes differ; no tolerance is substituted.'
    except Exception:
        errors.append(traceback.format_exc())
    finally:
        # Even a failed replay must leave evidence about whether it altered the bundle.
        if before is not None:
            try:
                after = json.loads(run('verify-after', bundle / 'experiments/completion/verify_bundle.py', bundle))
                write_json(out / 'verify_after.json', after)
                assert after == before
                assert sha(bundle / 'BUNDLE_MANIFEST.json') == manifest_hash
                assert not list(bundle.rglob('__pycache__')), 'Bytecode cache appeared inside the bundle.'
                unchanged = True
            except Exception:
                errors.append(traceback.format_exc())
        comparison = dict(all_byte_equal=bool(rows) and {row['summary'] for row in rows} == {'mask', 'loop', 'attack-metrics'}
                          and all(row['byte_equal'] for row in rows), checks=rows,
            bundle_verified_before=before is not None, bundle_verified_after=after is not None,
            bundle_unchanged=unchanged,
            bundle=str(bundle), bundle_manifest_sha256=manifest_hash, runtime_versions=versions,
            uv_lock_sha256=sha(bundle / 'uv.lock'), python=str(python),
            source_sha256={name: sha(out / 'source' / name) for name in ('replay_summaries.py', 'replay_summaries.sbatch')},
            elapsed_seconds=time.perf_counter() - started, errors=errors,
            manifest_timestamps_compared=False, raw_data_read=False, model_weights_loaded=False,
            summary_residual_arrays_loaded=False, metric_replay_residual_arrays_loaded=True,
            integrity_verifier_hashes_packaged_array_bytes=True,
            training_updates=0, threshold_updates=0, train4_used=False,
            scope='Same locked environment; exact summary and prediction-to-metric replay, not independent model replication.')
        write_json(out / 'comparison.json', comparison)
        write_json(out / 'status.json', dict(status='FAILED' if errors else 'COMPLETED'))
    if errors:
        raise RuntimeError('Packaged summary replay failed; preserve comparison.json and logs without overwriting.')
    print(json.dumps(dict(all_byte_equal=True, files_checked=len(rows), bundle_unchanged=True,
                         output=str(out), elapsed_seconds=time.perf_counter() - started), indent=2))


if __name__ == '__main__':
    main()
