"""Stage 2 CPU audit of frozen scale heads on all 680 existing HAI probes."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

# The frozen module sets CPU/BLAS environment variables before importing libraries.
import scale_pilot as sp
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE1 = 'results/reopen/conditional-scale-v1'
ATLAS = 'results/observability/hai-cpu-v1'
LOO = sp.LOO
REFERENCE = 'results/evidence_paths/reference-2021-v1'
REFERENCE_CHECKPOINT = '95b1788749f0bedad60d0f4d97ad275a21d6917bc85a88a63ea16f054c2a8f7d'
REFERENCE_TIME_THRESHOLD = .09169670033469621
CASE_SHA256 = '42ba588ab3a81f7c70ef42b398429456185002f450118eb40875e52d18d7d60a'
DIRECTIONS_SHA256 = '4886806f192a37fad244135087586be536a2fa3c7393dfe1824bf2e7267d9eaf'
MODELS = {'original': 'loo29-ridge', 'constant': 'scale-constant',
          'real': 'scale-real', 'rolled': 'scale-rolled'}
SOURCE_PATHS = sp.SOURCE_PATHS + ['experiments/observability/common.py'] + [
    f'experiments/reopen/{name}' for name in
    ('scale_probes.py', 'scale_probes.sbatch', 'SCALE_PROBE_PROTOCOL.md')]
DEADLINE = 540


def read(path):
    return json.loads(path.read_text())


def csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def required_paths(root):
    """The Stage1 manifest binds all its outputs, including the two selected states."""
    manifest = read(root / STAGE1 / 'manifest.json')
    assert all(not Path(p).is_absolute() and '..' not in Path(p).parts
               for p in manifest['output_sha256'])
    inputs = sp.INPUT_PATHS + ['experiments/reopen/SCALE_FREEZE.json']
    inputs += [f'{STAGE1}/{name}' for name in ('status.json', 'manifest.json')]
    inputs += [f'{STAGE1}/{name}' for name in manifest['output_sha256']]
    inputs += [f'{ATLAS}/{name}' for name in ('status.json', 'case_specs.json', 'directions.npz')]
    inputs += [f'{LOO}/{name}' for name in
               ('cases.csv', 'case_curves.npz', 'actual_response.csv', 'case_specs.json', 'directions.npz')]
    inputs += [f'{REFERENCE}/{name}' for name in
               ('status.json', 'manifest.json', 'backbone_config.json', 'thresholds.json')]
    return dict(source_sha256=sorted(set(SOURCE_PATHS)), input_sha256=sorted(set(inputs)))


def verify(root, freeze):
    expected = required_paths(root)
    for group in ('source_sha256', 'input_sha256'):
        assert set(freeze[group]) == set(expected[group]), f'Missing or unexpected {group} paths'
        for name, digest in freeze[group].items():
            actual = sp.sha(root / name)
            assert actual == digest, f'Changed {group}: {name}; actual={actual}, expected={digest}'
    assert sp.sha(Path(__file__)) == freeze['source_sha256']['experiments/reopen/scale_probes.py']


def load_module(root, name, relative):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def budget(started):
    if time.perf_counter() - started >= DEADLINE:
        raise TimeoutError('Nine-minute internal budget exhausted; retain artifacts and stop.')


def exact(actual, expected, label, out, checks):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
        np.savez(out / 'failure_arrays.npz', actual=actual, expected=expected)
        sp.write(out / 'failure_check.json', dict(check=label, actual_shape=actual.shape,
                 expected_shape=expected.shape, actual_dtype=str(actual.dtype), expected_dtype=str(expected.dtype)))
        raise AssertionError(f'Not exact: {label}; actual/expected retained.')
    checks.append(dict(check=label, exact=True, shape=list(actual.shape)))


def exact_table(actual, expected_path, destination, checks):
    actual.to_csv(destination, index=False)
    expected = csv(expected_path)
    try:
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
    except AssertionError:
        shutil.copy2(expected_path, destination.with_name('failure_expected_' + destination.name))
        raise
    checks.append(dict(check=destination.name, table_fields_exact=True,
                       csv_bytes_equal=sp.sha(destination) == sp.sha(expected_path), rows=len(actual)))


def validate_stage1(root):
    folder = root / STAGE1
    status, manifest, gate = [read(folder / name) for name in ('status.json', 'manifest.json', 'gate.json')]
    assert status['status'] == manifest['status'] == 'COMPLETED'
    assert status['stage1_pass'] and manifest['stage1_pass'] and gate['stage1_pass']
    assert all(row['passed'] for row in gate['checks']) and gate['candidate'] == 'real'
    assert manifest['normal_only'] and not manifest['attack_data_used'] and not manifest['train4_used']
    assert not manifest['atlas_read'] and not manifest['stage2_run'] and not manifest['loo_refit']
    assert manifest['prediction_mse_unchanged'] and manifest['fit_points'] == 393216
    old_freeze = read(folder / 'input_source_freeze.json')
    sp.verify_freeze(root, old_freeze)
    assert manifest['source_sha256'] == old_freeze['source_sha256']
    assert manifest['input_sha256'] == old_freeze['input_sha256']
    assert sp.sha(folder / 'input_source_freeze.json') == manifest['freeze_sha256']
    assert sp.sha(root / 'experiments/reopen/SCALE_FREEZE.json') == manifest['freeze_sha256']
    for name, digest in manifest['output_sha256'].items():
        assert sp.sha(folder / name) == digest, f'Stage1 output changed: {name}'
    assert all(row.get('exact', False) for row in read(folder / 'checks.json'))
    assert json.loads(json.dumps(sp.gate(csv(folder / 'normal.csv').to_dict('records')))) == gate
    return manifest


def normal_replay(root, real, loo, heads, fit_q90, out, checks, started):
    folder = root / STAGE1
    limits = read(folder / 'thresholds.json')['values']
    assert limits['original'] == read(root / LOO / 'thresholds.json')['time']
    all_scores, train3_scales, rows = {arm: {} for arm in MODELS}, {}, []
    for period, (record, begin, end) in sp.PERIODS.items():
        budget(started)
        x = real[record][begin:end]
        error = sp.residuals(x, loo)  # The original normal inference uses 8192-row BLAS blocks.
        exact(error, np.load(folder / f'{period}_loo_residuals.npy', allow_pickle=False),
              f'{period}/stage1_loo_residuals', out, checks)
        exact(error, np.load(root / LOO / f'{period}_residuals.npy', allow_pickle=False),
              f'{period}/original_loo_residuals', out, checks)
        for arm in MODELS:
            if arm == 'original':
                scale = np.ones(error.shape, dtype=np.float64)
                score = np.square(error).mean(1)
                expected = folder / f'{period}_loo_scores.npy'
            else:
                scale = (np.broadcast_to(fit_q90, error.shape).copy() if arm == 'constant'
                         else sp.scales(heads[arm], sp.context_for(x, arm == 'rolled'), fit_q90))
                exact(scale, np.load(folder / arm / f'{period}_scales.npy', allow_pickle=False),
                      f'{period}/{arm}/scales', out, checks)
                score = np.square(error / scale).mean(1)
                expected = folder / arm / f'{period}_scores.npy'
            exact(score, np.load(expected, allow_pickle=False), f'{period}/{arm}/scores', out, checks)
            all_scores[arm][period] = score
            if period == 'train3':
                train3_scales[arm] = scale
            rows.append(dict(arm=arm, period=period, **sp.alarm_summary(score, limits[arm])))
    # Verification only: no newly computed threshold is substituted into any score.
    for arm in MODELS:
        replay = float(np.quantile(np.concatenate([all_scores[arm][f'calibration{r}'] for r in (1, 2)]), .99))
        exact(np.asarray(replay), np.asarray(limits[arm]), f'{arm}/frozen_q99', out, checks)
    frame = pd.DataFrame(rows)
    # Match the Stage1 arm-major ordering when checking its saved table.
    frame['arm'] = pd.Categorical(frame.arm, categories=list(MODELS), ordered=True)
    frame['period'] = pd.Categorical(frame.period, categories=list(sp.PERIODS), ordered=True)
    frame = frame.sort_values(['arm', 'period']).reset_index(drop=True).astype({'arm': str, 'period': str})
    exact_table(frame, folder / 'normal.csv', out / 'normal_replay.csv', checks)
    return limits, train3_scales


def validate_specs(specs, targets, vectors):
    assert len(specs) == 680 and [s['case_id'] for s in specs] == list(range(680))
    assert all(s['record'] == 3 for s in specs)
    frame = pd.DataFrame(specs)
    coordinate = frame.channel.notna()
    assert coordinate.sum() == 600 and (~coordinate).sum() == 80
    assert set(frame.pattern) == {'step8', 'step128', 'step512', 'ramp512', 'sine128'}
    assert set(frame.sign) == {-1, 1} and frame.window.nunique() == 4
    assert set(frame.loc[coordinate, 'target']) == set(targets)
    assert frame.groupby(['pattern', 'sign']).size().eq(68).all()
    assert frame.loc[coordinate].groupby(['window', 'target', 'pattern', 'sign']).size().eq(1).all()
    assert frame.loc[~coordinate].groupby(['window', 'direction', 'pattern', 'sign']).size().eq(1).all()
    assert set(vectors) == set(frame.direction)
    assert all(v.shape == (15,) and np.isfinite(v).all() for v in vectors.values())
    return frame


def summarize(cases, out):
    table = cases.copy()
    table['family'] = np.where(table.channel.notna(), 'coordinate', 'coordinated')
    fields = ['coverage', 'preexisting_coverage', 'new_coverage', 'onset5_new_coverage',
              'interior132_new_coverage', 'post132_new_coverage', 'hit',
              'target_hit1', 'target_hit3', 'joint_hit1']
    for name in fields:
        table[name] = pd.to_numeric(table[name], errors='raise')
    keys = {'by_shape.csv': ['arm', 'family', 'pattern'],
            'by_target.csv': ['arm', 'family', 'direction', 'target', 'pattern'],
            'by_background.csv': ['arm', 'family', 'window', 'pattern'],
            'by_sign.csv': ['arm', 'family', 'sign', 'pattern']}
    for name, columns in keys.items():
        group = table.groupby(columns, sort=True, dropna=False)
        result = group[fields].mean()
        result.insert(0, 'cases', group.size())
        result.reset_index().to_csv(out / name, index=False)
    return table


def probe_gate(cases):
    selected = cases[cases.channel.notna()]
    assert len(selected) == 4 * 600
    grouped = selected.groupby(['arm', 'pattern'])[['new_coverage', 'interior132_new_coverage',
                                                   'post132_new_coverage']].mean()
    checks = []
    def compare(name, pattern, field, margin):
        candidate = float(grouped.loc[('real', pattern), field])
        reference = float(grouped.loc[('original', pattern), field])
        checks.append(dict(check=name, pattern=pattern, metric=field, cases=120,
                           candidate=candidate, reference='original_loo', reference_value=reference,
                           required_difference=margin, difference=candidate - reference,
                           passed=candidate >= reference + margin, status='EVALUATED'))
    for pattern in ('step128', 'step512'):
        compare('whole_coverage_within_5pp_of_loo', pattern, 'new_coverage', -.05)
    compare('interior512_coverage_within_5pp_of_loo', 'step512', 'interior132_new_coverage', -.05)
    for pattern in ('step8', 'ramp512', 'sine128'):
        compare('coverage_within_10pp_of_loo', pattern, 'new_coverage', -.10)
    for pattern in ('step8', 'step128', 'step512', 'ramp512', 'sine128'):
        value = float(grouped.loc[('real', pattern), 'post132_new_coverage'])
        checks.append(dict(check='post132_new_alarm_at_most_5pct', pattern=pattern, cases=120,
                           candidate=value, upper_bound=.05, passed=value <= .05, status='EVALUATED'))
    hit = selected.groupby('arm').joint_hit1.mean()
    checks.append(dict(check='all600_joint_hit1_within_5pp_of_loo', cases=600,
                       candidate=float(hit['real']), reference='original_loo', reference_value=float(hit['original']),
                       difference=float(hit['real'] - hit['original']), required_difference=-.05,
                       passed=bool(hit['real'] >= hit['original'] - .05), status='EVALUATED'))
    # No available R50 reference-2021 atlas: never substitute the historical A800 CATCH or a selected-loss path arm.
    for pattern, field in [('step128', 'new_coverage'), ('step512', 'new_coverage'),
                           ('step512', 'interior132_new_coverage')]:
        checks.append(dict(check='coverage_at_least_20pp_above_catch', pattern=pattern, metric=field,
                           cases=120, candidate=float(grouped.loc[('real', pattern), field]),
                           reference='reference-2021-v1', reference_value=None, required_difference=.20,
                           passed=None, status='PENDING_REFERENCE_GPU'))
    evaluated = [row for row in checks if row['status'] == 'EVALUATED']
    known_pass = all(row['passed'] for row in evaluated)
    return dict(stage=2, stage1_pass=True, cpu_necessary_gates_pass=known_pass,
                stage2_pass=None if known_pass else False,
                decision='WAIT_REFERENCE_ATLAS' if known_pass else 'STOP', candidate='real',
                checks=checks, evaluated_checks=len(evaluated), pending_checks=3,
                reference_atlas_required_to_decide=known_pass,
                failure_does_not_change_pending_checks=True,
                interpretation='All known gates are necessary; pending CATCH comparisons cannot imply overall PASS.')


def main(args):
    root, out = args.root.resolve(), args.root.resolve() / args.out
    out.mkdir(parents=True, exist_ok=False)
    started, progress, checks = time.perf_counter(), dict(stage='integrity'), []
    sp.write(out / 'status.json', dict(status='RUNNING', stage=2))
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(signum, sp.interrupted)
    try:
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        freeze_path = root / 'experiments/reopen/SCALE_PROBE_FREEZE.json'
        freeze_digest, freeze = sp.sha(freeze_path), read(freeze_path)
        shutil.copy2(freeze_path, out / 'input_source_freeze.json')
        verify(root, freeze)
        stage1 = validate_stage1(root)
        reference = read(root / REFERENCE / 'manifest.json')
        assert read(root / REFERENCE / 'status.json')['status'] == 'COMPLETED'
        assert reference['checkpoint_sha256'] == REFERENCE_CHECKPOINT
        assert reference['seed'] == 2021 and reference['updates'] == 1152 and reference['best_epoch'] == 11
        assert read(root / REFERENCE / 'thresholds.json')['time'] == REFERENCE_TIME_THRESHOLD
        assert sp.sha(root / ATLAS / 'case_specs.json') == CASE_SHA256
        assert sp.sha(root / ATLAS / 'directions.npz') == DIRECTIONS_SHA256
        reference_identity = dict(folder=REFERENCE, checkpoint_sha256=REFERENCE_CHECKPOINT,
            checkpoint_identity_source='pinned trainer manifest; checkpoint not read or rehashed in CPU stage2',
            checkpoint_loaded=False, score='time', threshold=REFERENCE_TIME_THRESHOLD,
            manifest_sha256=sp.sha(root / REFERENCE / 'manifest.json'),
            backbone_config_sha256=sp.sha(root / REFERENCE / 'backbone_config.json'),
            thresholds_sha256=sp.sha(root / REFERENCE / 'thresholds.json'),
            case_specs_sha256=CASE_SHA256, directions_sha256=DIRECTIONS_SHA256,
            fit_updates=1152, fit_seed=2021, selected_epoch=11,
            inference_contract='original B1/2048/50 slots; first29 plus21zero; all15 target time scores',
            inference_rng='2021 + 300000 + absolute_start // 2048', status='PENDING_REFERENCE_GPU')
        sp.write(out / 'reference_identity.json', reference_identity)
        for name in SOURCE_PATHS:
            destination = out / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, destination)
        for name in ('manifest.json', 'gate.json', 'thresholds.json', 'config.json'):
            shutil.copy2(root / STAGE1 / name, out / ('stage1_' + name))
        runtime = dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
                       cpu_threads=4, torch_interop_threads=1, cuda_used=False,
                       slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                       source_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                                             text=True).strip())
        sp.write(out / 'runtime.json', runtime)
        oc = load_module(root, 'scale_probe_observability', 'experiments/observability/common.py')
        ridge = load_module(root, 'scale_probe_ridge', 'experiments/evidence_paths/path_ridge.py')
        assert oc.WIDTH == 2048 and oc.HISTORY == 132
        assert read(root / ATLAS / 'status.json')['status'] == 'COMPLETED'
        columns = read(root / sp.DATA / 'columns.json')
        targets, base = columns['targets'], columns['base']
        assert targets == stage1['targets'] and base[15:29] == stage1['context_names']
        assert len(targets) == 15 and len(base) == 29 and base[:15] == targets
        real = {r: np.load(root / sp.DATA / f'train{r}_real.npy', mmap_mode='r', allow_pickle=False)
                for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        with np.load(root / LOO / 'model.npz', allow_pickle=False) as saved:
            loo = {key: saved[key].copy() for key in ('coefficient', 'intercept', 'fit_examples')}
        assert loo['coefficient'].dtype == np.float64 and loo['coefficient'].shape == (29, 15)
        assert np.array_equal(np.diag(loo['coefficient'][:15]), np.zeros(15))
        fit_q90 = np.load(root / STAGE1 / 'fit_q90.npy', allow_pickle=False)
        assert fit_q90.shape == (15,) and fit_q90.dtype == np.float64
        assert np.isfinite(fit_q90).all() and np.all(fit_q90 >= sp.Q_FLOOR)
        heads, state_before = {}, {}
        for arm in ('real', 'rolled'):
            saved = torch.load(root / STAGE1 / arm / 'selected.pt', map_location='cpu', weights_only=True)
            selection = stage1['selections'][arm]
            assert saved['seed'] == 2021 and saved['arm'] == arm and saved['epoch'] == selection['selected_epoch']
            assert saved['validation_pinball'] == selection['validation_pinball']
            heads[arm] = sp.ScaleHead().cpu().eval(); heads[arm].load_state_dict(saved['state_dict'])
            state_before[arm] = sp.state_sha(heads[arm].state_dict())
            assert state_before[arm] == selection['selected_state_sha256']
        progress['stage'] = 'normal_replay'
        limits, full_scales = normal_replay(root, real, loo, heads, fit_q90, out, checks, started)
        sp.write(out / 'checks.json', checks)
        specs = read(root / ATLAS / 'case_specs.json')
        with np.load(root / ATLAS / 'directions.npz', allow_pickle=False) as archive:
            vectors = {name: archive[name].copy() for name in archive.files}
        spec_frame = validate_specs(specs, targets, vectors)
        loo_manifest = read(root / LOO / 'manifest.json')
        for name in ('case_specs.json', 'directions.npz'):
            assert sp.sha(root / ATLAS / name) == sp.sha(root / LOO / name)
            assert sp.sha(root / ATLAS / name) == loo_manifest['data_hashes'][f'{ATLAS}/{name}']
            shutil.copy2(root / ATLAS / name, out / name)
        max_length = max(s['duration'] for s in specs) + oc.HISTORY
        curves, per_arm, responses, caches = {}, {arm: [] for arm in MODELS}, {arm: [] for arm in MODELS}, {}
        for arm in MODELS:
            (out / arm).mkdir()
            curves[arm] = dict(scores=np.zeros((680, max_length)), baseline_scores=np.zeros((680, max_length)),
                valid_lengths=np.zeros(680, dtype=np.int64), event_mean_channel_energy=np.zeros((680, 15)),
                baseline_event_mean_channel_energy=np.zeros((680, 15)))
        data = dict(arrays={3: real[3][:, :15]})
        exclusion = []
        # These full-period context arrays define roll2048. No rolling a case window.
        full_context = {arm: sp.context_for(real[3][:124928], arm == 'rolled') for arm in ('real', 'rolled')}
        for s in specs:
            budget(started); progress.update(stage='probe', case_id=s['case_id'])
            clean15, changed15, a, b = oc.changed_window(data, s, vectors)
            start, duration, cid = s['absolute_start'], s['duration'], s['case_id']
            clean = np.array(real[3][start - oc.HISTORY:start + oc.WIDTH], dtype=np.float32, order='C')
            exact(clean[:, :15], clean15, f'case{cid}/clean_input', out, checks)
            clean[:, 29:] = 0
            changed = clean.copy(); changed[:, :15] = changed15
            exact(changed[:, 15:29], clean[:, 15:29], f'case{cid}/target_only_context_unchanged', out, checks)
            if start not in caches:
                prediction = ridge.predict(clean, loo)
                caches[start] = dict(prediction=prediction,
                    error=np.asarray(clean[:, :15], dtype=np.float64) - prediction)
            prediction = ridge.predict(changed, loo)
            baseline = caches[start]['error'][a:b + oc.HISTORY]
            error = (np.asarray(changed[:, :15], dtype=np.float64) - prediction)[a:b + oc.HISTORY]
            assert error.shape == baseline.shape == (duration + oc.HISTORY, 15)
            assert np.isfinite(error).all() and np.isfinite(baseline).all()
            if s['channel'] is not None:
                j = s['channel']
                exact(prediction[:, j], caches[start]['prediction'][:, j],
                      f'case{cid}/loo_selected_target_exclusion', out, checks)
            begin, end = start - oc.HISTORY + a, start - oc.HISTORY + b + oc.HISTORY
            assert 0 <= begin < end <= 124928
            absolute = np.arange(begin, end)
            # Record-level indexing keeps the rolled context's wrapping outside local cases.
            for arm in ('real', 'rolled'):
                source = (absolute - 2048) % 124928 if arm == 'rolled' else absolute
                exact(full_context[arm][begin:end], np.array(real[3][source, 15:29], dtype=np.float32, order='C'),
                      f'case{cid}/{arm}/global_context_index', out, checks)
            exclusion.append(dict(case_id=cid, coordinate=s['channel'] is not None,
                all14_context_unchanged=True, all15_scale_unchanged_by_target_only_input=True,
                selected_loo_prediction_unchanged=True if s['channel'] is not None else None,
                absolute_score_begin=begin, absolute_score_end=end, rolled_period_length=124928))
            delta = changed15[a:b].astype(np.float64) - clean15[a:b].astype(np.float64)
            for arm, name in MODELS.items():
                scale = full_scales[arm][begin:end]
                value, clean_value = (error, baseline) if arm == 'original' else (error / scale, baseline / scale)
                energy, baseline_energy = np.square(value), np.square(clean_value)
                score, clean_score = energy.mean(1), baseline_energy.mean(1)
                per_arm[arm].extend(oc.case_metrics({name: score}, {name: energy}, {name: clean_score},
                                                  {name: limits[arm]}, s, duration))
                response = ridge.response_metrics(value[:duration], clean_value[:duration], delta, s, oc.HISTORY)
                response['model'] = name
                responses[arm].append(response)
                store = curves[arm]
                store['scores'][cid, :len(score)], store['baseline_scores'][cid, :len(score)] = score, clean_score
                store['valid_lengths'][cid] = len(score)
                store['event_mean_channel_energy'][cid] = energy[:duration].mean(0)
                store['baseline_event_mean_channel_energy'][cid] = baseline_energy[:duration].mean(0)
            if cid % 100 == 0:
                sp.write(out / 'progress.json', dict(**progress, elapsed_seconds=time.perf_counter() - started))
                print(json.dumps(progress), flush=True)
        progress['stage'] = 'anchor_replay'
        for arm in MODELS:
            pd.DataFrame(per_arm[arm]).to_csv(out / arm / 'cases.csv', index=False)
            pd.DataFrame(responses[arm]).to_csv(out / arm / 'actual_response.csv', index=False)
            np.savez_compressed(out / arm / 'case_curves.npz', **curves[arm])
        exact_table(pd.DataFrame(per_arm['original']), root / LOO / 'cases.csv',
                    out / 'loo_cases_replay.csv', checks)
        exact_table(pd.DataFrame(responses['original']), root / LOO / 'actual_response.csv',
                    out / 'loo_response_replay.csv', checks)
        with np.load(root / LOO / 'case_curves.npz', allow_pickle=False) as old:
            assert set(old.files) == set(curves['original'])
            for key in old.files:
                exact(curves['original'][key], old[key], f'original_loo/{key}', out, checks)
        combined = pd.concat([pd.DataFrame(per_arm[arm]).assign(arm=arm) for arm in MODELS], ignore_index=True)
        assert len(combined) == 2720 and not combined.duplicated(['arm', 'case_id']).any()
        for arm in MODELS:
            pd.testing.assert_frame_equal(combined.loc[combined.arm == arm, spec_frame.columns].reset_index(drop=True),
                                          spec_frame, check_dtype=False, check_exact=True)
        combined.to_csv(out / 'cases.csv', index=False)
        pd.DataFrame(exclusion).to_csv(out / 'target_exclusion.csv', index=False)
        pd.concat([pd.DataFrame(responses[arm]).assign(arm=arm,
            response_units='original_residual' if arm == 'original' else 'residual_divided_by_frozen_scale')
            for arm in MODELS], ignore_index=True).to_csv(out / 'response.csv', index=False)
        table = summarize(combined, out)
        decision = probe_gate(table)
        progress['stage'] = 'final_integrity'
        for arm in heads:
            exact(np.asarray(sp.state_sha(heads[arm].state_dict())), np.asarray(state_before[arm]),
                  f'{arm}/state_unchanged', out, checks)
            assert all(p.grad is None for p in heads[arm].parameters())
        budget(started); verify(root, freeze); validate_stage1(root)
        assert sp.sha(freeze_path) == freeze_digest
        sp.write(out / 'checks.json', checks)
        sp.write(out / 'gate.json', decision)
        sp.write(out / 'manifest.json', dict(status='COMPLETED', stage=2, candidate='real',
            decision=decision['decision'], stage2_pass=decision['stage2_pass'], cpu_only=True,
            training=False, threshold_updates=0, new_seed_evaluations=0, attacks_used=False, train4_used=False,
            observed_attack_labels_used=False, original_loo_cases_curves_exact=True,
            normal_periods_exact=5, cases_per_arm=680, coordinate_cases_per_arm=600,
            coordinated_cases_per_arm=80, arms=MODELS, periods=sp.PERIODS, targets=targets,
            reference_catch_atlas_evaluated=False, reference_catch_gates_pending=3,
            reference_identity=reference_identity,
            input_sha256=freeze['input_sha256'], source_sha256=freeze['source_sha256'],
            freeze_sha256=freeze_digest, stage1_manifest_sha256=sp.sha(root / STAGE1 / 'manifest.json'),
            runtime=runtime, output_sha256={str(p.relative_to(out)): sp.sha(p) for p in sorted(out.rglob('*'))
                if p.is_file() and p.name not in ('status.json', 'manifest.json')},
            elapsed_seconds=time.perf_counter() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        sp.write(out / 'status.json', dict(status='COMPLETED', stage=2, decision=decision['decision'],
                    stage2_pass=decision['stage2_pass'], elapsed_seconds=time.perf_counter() - started))
        print(json.dumps(dict(status='COMPLETED', decision=decision)), flush=True)
    except Exception:
        sp.write(out / 'status.json', dict(status='FAILED', progress=progress,
                 elapsed_seconds=time.perf_counter() - started, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not disable integrity checks with python -O.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=Path('results/reopen/conditional-scale-probes-v1'))
    parser.add_argument('--list-freeze-paths', action='store_true')
    args = parser.parse_args()
    if args.list_freeze_paths:
        print(json.dumps(required_paths(args.root.resolve()), indent=2))
    else:
        main(args)
