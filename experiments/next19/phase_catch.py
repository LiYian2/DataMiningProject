"""Frozen CATCH response to the paired, spectrum-preserving timing probes."""
import hashlib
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

START = time.perf_counter()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'results/relations/normal-data-2021'
REF = ROOT / 'results/evidence_paths/reference-2021-v1'
CPU = ROOT / 'results/next19/phase-cpu-v1'
OUT = ROOT / 'results/next19/phase-catch-v1'
FREEZE = HERE / 'PHASE_CATCH_FREEZE.json'
CHECKPOINT = '95b1788749f0bedad60d0f4d97ad275a21d6917bc85a88a63ea16f054c2a8f7d'
WIDTH, BUDGET = 2048, 540
FORMS = ('time', 'frequency', 'joint')
PERIOD_NAMES = ('validation1', 'validation2', 'calibration1', 'calibration2', 'train3')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def required_inputs():
    paths = [DATA / name for name in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl')]
    paths += [DATA / f'train{record}_real.npy' for record in (1, 2, 3)]
    paths += [REF / name for name in ('status.json', 'manifest.json', 'backbone_config.json',
                                      'checkpoint.pt', 'thresholds.json')]
    paths += [REF / f'{period}_residuals.npy' for period in PERIOD_NAMES]
    paths += [REF / f'{period}_{form}_scores.npy' for period in PERIOD_NAMES for form in FORMS]
    # Bind the completed CPU result, including its sources, checks and STOP/PASS.
    # Its candidate gate is not an eligibility condition for this separate audit.
    paths += [CPU / name for name in ('status.json', 'manifest.json')]
    paths += [CPU / name for name in read(CPU / 'manifest.json')['output_sha256']]
    return {str(path.relative_to(ROOT)) for path in paths}


def project_sources():
    paths = {HERE / name for name in ('phase_catch.py', 'phase_catch.sbatch', 'PHASE_CATCH_PROTOCOL.md',
                                      'phase_pilot.py', 'phase_cpu.sbatch', 'PHASE_PROTOCOL.md')}
    paths.update((ROOT / 'pyproject.toml', ROOT / 'uv.lock'))
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve()
        if path.suffix == '.py' and (path.is_relative_to(ROOT / 'experiments') or path.is_relative_to(ROOT / 'CATCH')):
            paths.add(path)
    paths.update((ROOT / 'CATCH/ts_benchmark/baselines/catch').rglob('*.py'))
    return {str(path.relative_to(ROOT)) for path in paths}


def verify(frozen):
    assert set(frozen['input_sha256']) == required_inputs(), 'Input ledger differs from required completed CPU/reference assets.'
    assert project_sources() <= set(frozen['source_sha256']), sorted(project_sources() - set(frozen['source_sha256']))
    for group in ('source_sha256', 'input_sha256'):
        for name, digest in frozen[group].items():
            path = (ROOT / name).resolve()
            assert path.is_relative_to(ROOT) and sha(path) == digest, name
    assert frozen['input_sha256'][str((REF / 'checkpoint.pt').relative_to(ROOT))] == CHECKPOINT


def stop(signum, frame):
    raise TimeoutError(f'Signal {signum}; fixed {BUDGET}s budget, no automatic continuation.')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    phase, case_id, last, model, handles = 'imports', None, {}, None, []
    checks, forward_rows, rows, certificates = [], [], [], []
    write(OUT / 'status.json', dict(status='RUNNING', phase=phase, slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    signal.signal(signal.SIGALRM, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET - (time.perf_counter() - START)))
    try:
        from types import SimpleNamespace
        import numpy as np
        import pandas as pd
        import torch
        import phase_pilot as pp
        sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
        import context_factorial as cf

        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        assert pp.ROOT == ROOT and pp.DATA == DATA and pp.WIDTH == WIDTH
        assert tuple(pp.PERIODS) == PERIOD_NAMES
        phase = 'source_and_input_freeze'
        frozen = read(FREEZE)
        verify(frozen)
        freeze_sha = sha(FREEZE)
        shutil.copyfile(FREEZE, OUT / 'input_source_freeze.json')
        for name, digest in frozen['source_sha256'].items():
            destination = OUT / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
            assert sha(destination) == digest
        source_commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        for folder in (DATA, REF, CPU):
            assert read(folder / 'status.json')['status'] == 'COMPLETED', str(folder)
        cpu_manifest = read(CPU / 'manifest.json')
        cpu_freeze = read(CPU / 'input_source_freeze.json')
        assert cpu_manifest['source_sha256'] == cpu_freeze['source_sha256']
        assert cpu_manifest['input_sha256'] == cpu_freeze['input_sha256']
        assert cpu_manifest['freeze_sha256'] == sha(CPU / 'input_source_freeze.json')
        pp.verify(cpu_freeze)
        for name, digest in cpu_manifest['output_sha256'].items():
            path = (CPU / name).resolve()
            assert path.is_relative_to(CPU) and sha(path) == digest, name
        assert (cpu_manifest['cases'], cpu_manifest['targeted_cases'], cpu_manifest['common_shift_cases']) == (512, 480, 32)
        assert cpu_manifest['calibration_windows'] == 32 and cpu_manifest['quantile'] == .95
        assert not cpu_manifest['attack_data_used'] and not cpu_manifest['train4_used']
        specs = pp.specifications()
        assert specs == read(CPU / 'case_specs.json')
        assert len(specs) == len({spec['case_id'] for spec in specs}) == 512
        write(OUT / 'case_specs.json', specs)
        write(OUT / 'cpu_identity.json', dict(manifest_sha256=sha(CPU / 'manifest.json'),
            decision=read(CPU / 'gate.json')['decision'], source_commit=cpu_manifest['source_commit'],
            meaning='Separate frozen-CATCH behavior audit; no change to the CPU candidate gate.'))

        metadata, data_metadata = read(REF / 'manifest.json'), read(DATA / 'manifest.json')
        assert metadata['checkpoint_sha256'] == CHECKPOINT
        assert metadata['seed'] == 2021 and metadata['evaluation_rng_base'] == 2021
        assert metadata['updates'] == 1152 and metadata['parameters'] == 386726720
        assert metadata['torch_version'] == torch.__version__
        assert metadata['data_manifest_sha256'] == sha(DATA / 'manifest.json')
        assert data_metadata['scaler_sha256'] == sha(DATA / 'scaler.pkl') and data_metadata['fit_points'] == 393216
        assert not metadata['train4_used'] and not metadata['attack_data_used'] and not data_metadata['train4_used']
        columns = read(DATA / 'columns.json')
        assert len(columns['base']) == 29 and len(columns['targets']) == 15
        assert columns['base'][:15] == columns['targets']
        real = {record: np.load(DATA / f'train{record}_real.npy', mmap_mode='r') for record in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        config = read(REF / 'backbone_config.json')
        assert config['seq_len'] == WIDTH and config['c_in'] == 50 and config['e_layers'] == 3
        assert config['affine'] == config['subtract_last'] == 0
        phase = 'load_frozen_reference'
        model, initial_digest = cf.initial_model(SimpleNamespace(**config), 'frequency')
        assert initial_digest == metadata['initial_state_sha256']
        handles = cf.strict_attention(model)
        model.load_state_dict(torch.load(REF / 'checkpoint.pt', map_location='cpu', weights_only=True))
        model.eval()
        flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        assert all(flags.values()) and all(parameter.grad is None for parameter in model.parameters())
        state_before = cf.state_digest(model)
        masses = []
        for attention, _ in model.frequency_transformer.transformer.layers:
            handles.append(attention.fn.register_forward_hook(lambda module, args, value:
                masses.append(float((value[1] * (model.mask_generator.last_mask[:, None] == 0)).sum(-1).max()))))

        def rng_digest():
            return dict(cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                        cuda=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())

        def forward(values29, record, start, label):
            nonlocal last
            assert values29.shape == (WIDTH, 29) and values29.dtype == np.float32 and np.isfinite(values29).all()
            values = np.zeros((WIDTH, 50), dtype=np.float32)
            values[:, :29] = values29
            rng = 2021 + record * 100000 + start // WIDTH
            cf.seed(rng)
            last = dict(phase=phase, case_id=-1 if case_id is None else case_id, label=label, rng=rng, input=values,
                        cpu_rng=torch.get_rng_state().numpy(), cuda_rng=torch.cuda.get_rng_state().cpu().numpy())
            np.savez(OUT / 'last_forward.pending.npz', **last, checkpoint_sha256=CHECKPOINT)
            (OUT / 'last_forward.pending.npz').replace(OUT / 'last_forward.npz')
            write(OUT / 'last_forward.json', dict(phase=phase, case_id=case_id, label=label, rng=rng, checkpoint_sha256=CHECKPOINT))
            before_rng = rng_digest()
            masses.clear()
            tick = time.perf_counter()
            with torch.inference_mode():
                tensor = torch.from_numpy(values[None]).cuda()
                output, frequency, dc = model(tensor)
                assert all(torch.isfinite(value).all() for value in (output, frequency, dc))
                error = np.ascontiguousarray((tensor - output)[0, :, :15].cpu().numpy(), dtype=np.float32)
                mask = np.ascontiguousarray(model.mask_generator.last_mask.cpu().numpy(), dtype=np.uint8)
            assert len(masses) == 3 and max(masses) == 0
            assert mask.ndim == 3 and mask.shape[1:] == (50, 50)
            assert np.isin(mask, (0, 1)).all() and np.all(np.diagonal(mask, axis1=1, axis2=2) == 1)
            after_rng = rng_digest()
            off = ~np.eye(50, dtype=bool)
            record_row = dict(label=label, record=record, absolute_start=start, rng=rng,
                before_rng_sha256=before_rng, after_rng_sha256=after_rng,
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(), mask_shape=list(mask.shape),
                off_diagonal_density=float(mask[:, off].mean()), blocked_attention_mass_max=max(masses),
                seconds=time.perf_counter() - tick)
            forward_rows.append(record_row)
            last['residual'], last['mask'] = error, mask
            return error, mask, record_row

        phase = 'exact_five_period_replay'
        normal_errors, normal_scores, contributions, clean_info = {}, {}, {}, {}
        selected = {spec['window'] for spec in specs}
        for period, (record, a, b) in pp.PERIODS.items():
            blocks = []
            for start in range(a, b, WIDTH):
                error, mask, info = forward(np.array(real[record][start:start + WIDTH, :29], copy=True),
                                            record, start, f'normal-{period}-{start}')
                blocks.append(error)
                if period == 'train3' and start // WIDTH in selected:
                    clean_info[start // WIDTH] = (mask, info)
            actual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
            np.save(OUT / f'{period}_residuals.npy', actual)
            expected = np.load(REF / f'{period}_residuals.npy', allow_pickle=False)
            exact = bool(np.array_equal(actual, expected))
            checks.append(dict(check='normal_residual_exact', period=period, exact=exact))
            write(OUT / 'checks.json', checks)
            if not exact:
                np.savez(OUT / 'failed_normal_replay.npz', actual=actual, expected=expected, period=period)
                raise AssertionError(f'Exact normal residual replay failed: {period}')
            normal_errors[period] = actual
            energies = cf.energies(actual)
            normal_scores[period], contributions[period] = [], []
            for form in FORMS:
                point_score = energies[form].mean(1)
                np.save(OUT / f'{period}_{form}_scores.npy', point_score)
                expected_score = np.load(REF / f'{period}_{form}_scores.npy', allow_pickle=False)
                exact = bool(np.array_equal(point_score, expected_score))
                checks.append(dict(check='normal_point_score_exact', period=period, scoring=form, exact=exact))
                write(OUT / 'checks.json', checks)
                if not exact:
                    np.savez(OUT / 'failed_score_replay.npz', actual=point_score, expected=expected_score,
                             period=period, scoring=form)
                    raise AssertionError(f'Exact normal score replay failed: {period}/{form}')
                # Exactly the CPU pilot reduction order: per-channel temporal mean, then channel mean.
                channel = np.stack([block.mean(0) for block in energies[form].reshape(-1, WIDTH, 15)])
                contributions[period].append(channel)
                normal_scores[period].append(channel.mean(1))
            normal_scores[period] = np.stack(normal_scores[period], axis=1)
            contributions[period] = np.stack(contributions[period], axis=1)
        assert len(forward_rows) == 125 and len(clean_info) == 8
        assert all(item['exact'] for item in checks) and len(checks) == 20
        np.savez(OUT / 'window_scores.npz', **normal_scores)
        np.savez(OUT / 'normal_contributions.npz', **contributions)
        np.savez(OUT / 'clean_masks.npz', **{f'window{w}': value[0] for w, value in clean_info.items()})
        calibration = np.concatenate([normal_scores[f'calibration{record}'] for record in (1, 2)])
        assert calibration.shape == (32, 3)
        limits = np.quantile(calibration, .95, axis=0)
        assert np.isfinite(limits).all() and (limits > 0).all()
        write(OUT / 'thresholds.json', dict(zip(FORMS, map(float, limits))))
        normal_rows = []
        for period, values in normal_scores.items():
            for index, form in enumerate(FORMS):
                alarm = values[:, index] > limits[index]
                episodes = int(np.maximum(np.diff(np.r_[False, alarm].astype(int)), 0).sum())
                normal_rows.append(dict(period=period, arm='catch_reference_2021', scoring=form,
                    windows=len(values), threshold=float(limits[index]), mean_score=float(values[:, index].mean()),
                    alarms=int(alarm.sum()), window_fpr=float(alarm.mean()),
                    window_alarm_episodes_per_hour=episodes / (len(values) * WIDTH / 3600)))
        pd.DataFrame(normal_rows).to_csv(OUT / 'normal.csv', index=False)

        phase = 'paired_timing_probes'
        residuals = np.lib.format.open_memmap(OUT / 'case_residuals.npy', mode='w+', dtype=np.float32,
                                             shape=(512, WIDTH, 15))
        residuals[:] = np.nan
        timelines = np.full((512, 3, WIDTH), np.nan, dtype=np.float64)
        channel_energy = np.full((512, 3, 15), np.nan, dtype=np.float64)
        clean_timelines = {window: {form: energy.mean(1) for form, energy in
                           cf.energies(normal_errors['train3'][window][None]).items()} for window in selected}
        for spec in specs:
            case_id = spec['case_id']
            start, window, target = spec['start'], spec['window'], spec['target']
            clean = np.array(real[3][start:start + WIDTH, :29], copy=True)
            changed = pp.intervene(clean, spec)
            certificate = pp.numeric_certificate(clean, spec, changed)
            certificates.append(dict(spec, **certificate))
            error, mask, info = forward(changed, 3, start, f'case-{case_id:04d}')
            clean_mask, clean_record = clean_info[window]
            paired_rng = all(info[key] == clean_record[key] for key in ('before_rng_sha256', 'after_rng_sha256'))
            assert paired_rng
            residuals[case_id] = error
            residuals.flush()
            baseline_error = normal_errors['train3'][window]
            comparison_error = (np.roll(baseline_error, spec['shift'], axis=0)
                                if target is None else baseline_error)
            difference = error.astype(np.float64) - comparison_error
            energies = cf.energies(error[None])
            near = (np.arange(WIDTH) - spec['shift'] + 64) % WIDTH < 128
            assert int(near.sum()) == 128
            for index, form in enumerate(FORMS):
                energy = energies[form]
                timeline, channel = energy.mean(1), energy.mean(0)
                clean_timeline = clean_timelines[window][form]
                score = float(channel.mean())
                baseline = float(normal_scores['train3'][window, index])
                threshold = float(limits[index])
                alarm, clean_alarm = score > threshold, baseline > threshold
                order = np.argsort(-channel, kind='stable')
                timelines[case_id, index], channel_energy[case_id, index] = timeline, channel
                rows.append(dict(spec, arm='catch_reference_2021', scoring=form, score=score, clean_score=baseline,
                    threshold=threshold, alarm=bool(alarm), clean_alarm=bool(clean_alarm),
                    new_alarm=bool(alarm and not clean_alarm), score_delta=score - baseline,
                    changed_rms=certificate['changed_rms'], nonzero_change=certificate['nonzero_change'],
                    rank=(int(np.flatnonzero(order == target)[0]) + 1) if target is not None else None,
                    joint_hit1=bool(alarm and order[0] == target) if target is not None else None,
                    joint_hit3=bool(alarm and target in order[:3]) if target is not None else None,
                    joint_hit5=bool(alarm and target in order[:5]) if target is not None else None,
                    seam_points=int(near.sum()), seam_mean_score=float(timeline[near].mean()),
                    away_mean_score=float(timeline[~near].mean()),
                    clean_seam_mean_score=float(clean_timeline[near].mean()),
                    clean_away_mean_score=float(clean_timeline[~near].mean()),
                    seam_mean_score_delta=float((timeline - clean_timeline)[near].mean()),
                    away_mean_score_delta=float((timeline - clean_timeline)[~near].mean()),
                    seam_energy_fraction=float(timeline[near].sum() / timeline.sum()) if timeline.sum() > 0 else 0.,
                    residual_comparison='rolled_clean' if target is None else 'unaltered_clean',
                    residual_comparison_rms=float(np.sqrt(np.square(difference).mean())),
                    residual_comparison_max_abs=float(np.abs(difference).max()),
                    paired_rng_exact=paired_rng, mask_sha256=info['mask_sha256'],
                    mask_changed_fraction=float((mask != clean_mask).mean()),
                    common_shift_score_relative_error=(abs(score - baseline) / max(1., abs(baseline)))
                    if target is None else None))
            if (case_id + 1) % 64 == 0:
                pd.DataFrame(rows).to_csv(OUT / 'cases.csv', index=False)
                pd.DataFrame(forward_rows).to_csv(OUT / 'forward_log.csv', index=False)
                write(OUT / 'progress.json', dict(phase=phase, completed_cases=case_id + 1,
                    elapsed_seconds=time.perf_counter() - START))
                print(json.dumps(dict(completed_cases=case_id + 1, total=512)), flush=True)
        residuals.flush()
        assert np.isfinite(residuals).all() and np.isfinite(timelines).all() and np.isfinite(channel_energy).all()
        np.save(OUT / 'case_timeline_scores.npy', timelines)
        np.save(OUT / 'case_contributions.npy', channel_energy)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / 'cases.csv', index=False)
        pd.DataFrame(certificates).to_csv(OUT / 'certificates.csv', index=False)
        pd.DataFrame(forward_rows).to_csv(OUT / 'forward_log.csv', index=False)
        assert len(frame) == 1536 and len(frame[['case_id', 'scoring']].drop_duplicates()) == 1536
        assert len(forward_rows) == 637 and len(certificates) == 512
        for name, keys in [('by_score.csv', ['scoring', 'family']), ('by_target.csv', ['scoring', 'target']),
                           ('by_shift.csv', ['scoring', 'family', 'shift']),
                           ('by_background.csv', ['scoring', 'family', 'window'])]:
            frame.groupby(keys, dropna=False).agg(cases=('case_id', 'size'), alarm_rate=('alarm', 'mean'),
                new_alarm_rate=('new_alarm', 'mean'), mean_score_delta=('score_delta', 'mean'),
                mean_dose=('changed_rms', 'mean')).reset_index().to_csv(OUT / name, index=False)

        phase = 'final_integrity'
        state_after = cf.state_digest(model)
        assert state_before == state_after
        assert flags == {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        assert all(parameter.grad is None for parameter in model.parameters())
        verify(frozen)
        assert sha(FREEZE) == freeze_sha
        checks += [dict(check='fixed_weights_and_flags', exact=True, state_sha256=state_before, optimizer_updates=0),
                   dict(check='all_cases_paired_rng', exact=True, cases=512),
                   dict(check='all_column_multisets_and_power', exact_multisets=True, cases=512,
                        maximum_magnitude_relative_error=max(row['fourier_magnitude_relative_error'] for row in certificates)),
                   dict(check='strict_blocked_attention', maximum=0., forward_calls=637),
                   dict(check='source_and_inputs_unchanged', passed=True)]
        write(OUT / 'checks.json', checks)
        for handle in handles:
            handle.remove()
        products = {str(path.relative_to(OUT)): sha(path) for path in OUT.rglob('*')
                    if path.is_file() and path.name not in ('status.json', 'manifest.json')}
        write(OUT / 'manifest.json', dict(source_commit=source_commit, source_sha256=frozen['source_sha256'],
            input_sha256=frozen['input_sha256'], freeze_sha256=freeze_sha, output_sha256=products,
            checkpoint_sha256=CHECKPOINT, state_sha256_before=state_before, state_sha256_after=state_after,
            training_seed=2021, inference_base=2021, rng_formula='2021+record*100000+absolute_start//2048',
            targets=columns['targets'], base=columns['base'], zero_padding_columns=21,
            forward_calls=637, batch_size=1, normal_residual_replays=5, normal_point_score_replays=15,
            cases=512, targeted_cases=480, common_shift_cases=32, rows=1536, scoring=list(FORMS),
            primary_scoring='time', calibration_windows=32, quantile=.95, comparison='strict score > threshold',
            score_unit='mean over2048 times and15 target contributions; each score has its own q95',
            no_common_shift_invariance_assumed=True, cpu_candidate_decision=read(CPU / 'gate.json')['decision'],
            own_promotion_gate=None, training_updates=0, attack_data_used=False, train4_used=False,
            threshold_refit_on_probes=False, train3_is_development=True,
            cpu_manifest_sha256=sha(CPU / 'manifest.json'), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            hostname=os.uname().nodename, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
            torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0),
            elapsed_seconds=time.perf_counter() - START, internal_limit_seconds=BUDGET,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
        write(OUT / 'status.json', dict(status='COMPLETED', cases=512, forward_calls=637,
            slurm_job_id=os.environ.get('SLURM_JOB_ID'), elapsed_seconds=time.perf_counter() - START))
        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if 'np' in locals() and last:
            np.savez(OUT / 'failed_last_forward.npz', **last, checkpoint_sha256=CHECKPOINT)
        if 'pd' in locals():
            if rows:
                pd.DataFrame(rows).to_csv(OUT / 'partial_cases.csv', index=False)
            if forward_rows:
                pd.DataFrame(forward_rows).to_csv(OUT / 'forward_log.csv', index=False)
        write(OUT / 'checks.json', checks)
        write(OUT / 'status.json', dict(status='FAILED', phase=phase, case_id=case_id,
            traceback=traceback.format_exc(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            elapsed_seconds=time.perf_counter() - START, automatic_continuation=False))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not disable integrity assertions.'
    if '--list-freeze-paths' in sys.argv:
        import phase_pilot
        sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
        import context_factorial
        print(json.dumps(dict(source_sha256=sorted(project_sources()), input_sha256=sorted(required_inputs())), indent=2))
    else:
        main()
