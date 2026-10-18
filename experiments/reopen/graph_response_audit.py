"""Describe all15 saved prediction responses; keep the Stage A STOP unchanged."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '4'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'results/reopen/graph-stage-a-v1'
OUT = 'results/reopen/graph-response-audit-v1'
FILES = [f'experiments/reopen/{name}' for name in
         ('graph_response_audit.py', 'graph_response.sbatch', 'GRAPH_RESPONSE_PROTOCOL.md')]
SIZES = dict(same_group=4, opposite_group=4, other_known=4, unknown=3)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def required_paths(root):
    products = read(root / SOURCE / 'manifest.json')['output_sha256']
    assert all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in products)
    return dict(source_sha256=FILES,
                input_sha256=sorted({f'{SOURCE}/{p}' for p in products} |
                                    {f'{SOURCE}/manifest.json', f'{SOURCE}/status.json'}))


def verify(root, frozen):
    required = required_paths(root)
    for group in required:
        assert set(frozen[group]) == set(required[group])
        for name, expected in frozen[group].items():
            assert sha(root / name) == expected, name
    for name, expected in read(root / SOURCE / 'manifest.json')['output_sha256'].items():
        assert frozen['input_sha256'][f'{SOURCE}/{name}'] == expected, name
    assert sha(Path(__file__)) == frozen['source_sha256']['experiments/reopen/graph_response_audit.py']


def target_groups(certificate, command):
    scope = certificate['protected'][command]
    groups = certificate['groups']
    selected = dict(same_group=[j for j in groups[scope['source_group']] if j < 15],
                    opposite_group=list(scope['targets']),
                    other_known=[j for group in ('PC', 'CC') for j in groups[group] if j < 15],
                    unknown=[j for j in certificate['unknown_original_indices'] if j < 15])
    assert {g: len(v) for g, v in selected.items()} == SIZES
    assert sorted(j for values in selected.values() for j in values) == list(range(15))
    return {j: group for group, indices in selected.items() for j in indices}


def prediction(path):
    # Access only the saved prediction member, never the clean input member.
    with np.load(path, allow_pickle=False) as archive:
        values = archive['prediction']
    assert values.dtype == np.float32 and values.shape == (2048, 15) and np.isfinite(values).all()
    return values


def summarize(table, keys):
    return table.groupby(keys, sort=True, dropna=False).agg(
        target_cases=('rms', 'size'), distinct_cases=('case_id', 'nunique'),
        mean_rms=('rms', 'mean'), median_rms=('rms', 'median'), max_rms=('rms', 'max'),
        mean_ratio=('normalized_rms', 'mean'), median_ratio=('normalized_rms', 'median'),
        min_ratio=('normalized_rms', 'min'), max_ratio=('normalized_rms', 'max')).reset_index()


def main(root):
    folder, out = root / SOURCE, root / OUT
    out.mkdir(parents=True, exist_ok=False)
    started, rows, phase, case_id = time.perf_counter(), [], 'freeze', None
    write(out / 'status.json', dict(status='RUNNING', slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    def stop(signum, _frame):
        raise TimeoutError(f'Interrupted by signal {signum}; preserve artifacts and stop.')
    for signum in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    signal.setitimer(signal.ITIMER_REAL, 150)
    try:
        freeze_path = root / 'experiments/reopen/GRAPH_RESPONSE_FREEZE.json'
        frozen, freeze_sha = read(freeze_path), sha(freeze_path)
        shutil.copy2(freeze_path, out / 'input_source_freeze.json')
        verify(root, frozen)
        for name in FILES:
            destination = out / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, destination)
        manifest, status, gate = [read(folder / name) for name in ('manifest.json', 'status.json', 'gate.json')]
        assert status['status'] == 'COMPLETED' and status['gate_passed'] is False
        assert gate['decision'] == 'STOP' and gate['all_four_cells_pass'] is False
        assert manifest['cases'] == 256 and manifest['target_cases'] == 1024
        assert manifest['training_updates'] == 0 and not manifest['attack_data_used'] and not manifest['train4_used']
        shutil.copy2(folder / 'gate.json', out / 'stage_a_gate.json')
        certificate = read(folder / 'graph_certificate.json')
        cases = pd.read_csv(folder / 'cases.csv', float_precision='round_trip')
        original = pd.read_csv(folder / 'target_responses.csv', float_precision='round_trip')
        assert len(cases) == cases.case_id.nunique() == 256 and len(original) == 1024
        assert not original.duplicated(['case_id', 'target_index']).any()
        assert set(cases.command) == set(certificate['protected'])
        assert set(cases.period) == {'validation1', 'validation2'} and set(cases.inference_base) == {2021, 3021}
        assert set(cases.sign) == {-1, 1} and cases.groupby(['period', 'inference_base', 'command', 'sign']).size().eq(8).all()
        with np.load(folder / 'calibration_denominator.npz', allow_pickle=False) as archive:
            denominator, mse = archive['rmse'], archive['mse']
        assert denominator.dtype == np.float64 and denominator.shape == (15,)
        assert np.isfinite(denominator).all() and (denominator > 0).all()
        assert np.array_equal(denominator, np.sqrt(mse))
        cache, used = {}, set()
        phase = 'saved_predictions'
        for case in cases.to_dict('records'):
            case_id = case['case_id']
            clean_name = f"{case['period']}-rng{case['inference_base']}-w{case['window']:02d}-clean.npz"
            changed_name = case_id + '.npz'
            for name in (clean_name, changed_name):
                assert Path(name).name == name and f'predictions/{name}' in manifest['output_sha256']
                used.add(f'predictions/{name}')
            if clean_name not in cache:
                cache[clean_name] = prediction(folder / 'predictions' / clean_name)
            changed = prediction(folder / 'predictions' / changed_name)
            difference = changed.astype(np.float64) - cache[clean_name]  # Same arithmetic as Stage A.
            scope = certificate['protected'][case['command']]
            assert case['source_group'] == scope['source_group'] and case['protected_group'] == scope['protected_group']
            groups = target_groups(certificate, case['command'])
            for j in range(15):
                # Per-column reductions preserve the original1024 float operations.
                rms = float(np.sqrt(np.square(difference[:, j]).mean()))
                pre = float(np.sqrt(np.square(difference[:768, j]).mean()))
                inside = float(np.sqrt(np.square(difference[768:1280, j]).mean()))
                post = float(np.sqrt(np.square(difference[1280:, j]).mean()))
                rows.append(dict(case, target=certificate['names'][j], target_index=j, response_group=groups[j],
                    prediction_change_rms=rms, calibration_rmse=float(denominator[j]), ratio=rms/float(denominator[j]),
                    pre_rms=pre, inside_rms=inside, post_rms=post,
                    pre_ratio=pre/float(denominator[j]), inside_ratio=inside/float(denominator[j]), post_ratio=post/float(denominator[j])))
        assert len(cache) == 32 and len(used) == 288
        assert used == {p for p in manifest['output_sha256'] if p.startswith('predictions/')}
        table = pd.DataFrame(rows)
        assert len(table) == 3840 and not table.duplicated(['case_id', 'target_index']).any()
        for group, size in SIZES.items():
            counts = table[table.response_group == group].groupby('case_id').size()
            assert len(counts) == 256 and counts.eq(size).all()
        table.to_csv(out / 'all_target_responses.csv', index=False)
        phase = 'exact_original_replay'
        old_index = pd.MultiIndex.from_frame(original[['case_id', 'target_index']])
        replay = table[table.response_group == 'opposite_group'].set_index(['case_id', 'target_index'])
        assert len(replay) == 1024 and set(replay.index) == set(old_index)
        replay = replay.loc[old_index].reset_index()[original.columns]
        replay.to_csv(out / 'opposite_group_replay.csv', index=False)
        try:
            pd.testing.assert_frame_equal(replay, original, check_dtype=False, check_exact=True)
        except AssertionError:
            shutil.copy2(folder / 'target_responses.csv', out / 'failure_expected_target_responses.csv')
            raise
        write(out / 'checks.json', dict(original_rows=1024, original_metadata_and_metrics_exact=True,
            original_csv_bytes_equal=sha(out / 'opposite_group_replay.csv') == sha(folder / 'target_responses.csv'),
            all_targets=15, cases=256, all_target_rows=3840, clean_predictions=32, corrupt_predictions=256,
            group_target_counts=SIZES, original_decision='STOP', new_gate=None))
        phase = 'descriptive_summaries'
        segments = dict(full=('prediction_change_rms', 'ratio'), pre768=('pre_rms', 'pre_ratio'),
                        inside512=('inside_rms', 'inside_ratio'), post768=('post_rms', 'post_ratio'))
        common = ['case_id', 'period', 'inference_base', 'command', 'sign', 'window', 'target', 'target_index', 'response_group']
        long = pd.concat([table[common].assign(segment=name, rms=table[rms], normalized_rms=table[ratio])
                          for name, (rms, ratio) in segments.items()], ignore_index=True)
        views = {'by_group.csv': ['response_group', 'segment'],
                 'by_period_stream_command_sign_group.csv': ['period', 'inference_base', 'command', 'sign', 'response_group', 'segment'],
                 'by_target.csv': ['period', 'inference_base', 'command', 'sign', 'target', 'response_group', 'segment'],
                 'by_background.csv': ['period', 'inference_base', 'command', 'sign', 'window', 'response_group', 'segment']}
        for name, keys in views.items():
            summarize(long, keys).to_csv(out / name, index=False)
        verify(root, frozen)
        assert sha(freeze_path) == freeze_sha and read(folder / 'gate.json') == gate
        (out / 'RESULTS.md').write_text('# Saved prediction response diagnostic\n\n'
            'Stage A remains STOP. No new gate, fitting, forward pass or GPU work.\n\n'
            'All15 targets and all256 cases are retained; original1024 rows replay exactly. '
            'Group sizes are4/4/4/3, so compare means with counts, not pooled energy totals. '
            'These fixed-checkpoint digital perturbations do not establish causal/physical independence.\n\n'
            'Full-window descriptive summary:\n\n```text\n' +
            summarize(long[long.segment == 'full'], ['response_group']).to_string(index=False) + '\n```\n')
        write(out / 'manifest.json', dict(status='COMPLETED', original_decision='STOP', new_gate=None,
            actual_model_forward_calls=0, training_updates=0, gpu_used=False, raw_features_read=False, weights_read=False,
            original_rows_exact=1024, rows=3840, cases=256, targets=15, group_target_counts=SIZES,
            source_sha256=frozen['source_sha256'], input_sha256=frozen['input_sha256'], freeze_sha256=freeze_sha,
            source_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
            input_artifacts_unchanged=True, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
            elapsed_seconds=time.perf_counter()-started,
            output_sha256={str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'status.json'}))
        write(out / 'status.json', dict(status='COMPLETED', original_decision='STOP', new_gate=None,
                                      elapsed_seconds=time.perf_counter()-started))
        signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if rows:
            pd.DataFrame(rows).to_csv(out / 'partial_target_responses.csv', index=False)
        write(out / 'status.json', dict(status='FAILED', phase=phase, case_id=case_id,
            traceback=traceback.format_exc(), original_decision='STOP', automatic_continuation=False))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not disable integrity checks.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--list-freeze-paths', action='store_true')
    args = parser.parse_args()
    if args.list_freeze_paths:
        print(json.dumps(required_paths(args.root.resolve()), indent=2))
    else:
        main(args.root.resolve())
