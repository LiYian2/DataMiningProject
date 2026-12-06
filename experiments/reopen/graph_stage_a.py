"""Normal-only, fixed-checkpoint graph mechanism screen. Launch graph_run.sh."""
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

START = time.perf_counter()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'results/reopen/graph-stage-a-v1'
REF = ROOT / 'results/evidence_paths/reference-2021-v1'
DATA = ROOT / 'results/relations/normal-data-2021'
FREEZE = HERE / 'GRAPH_FREEZE.json'
BASES = (2021, 3021)
WIDTH, LEFT, RIGHT = 2048, 768, 1280


def write(path, value):
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def deadline(_signum, _frame):
    raise TimeoutError('Stage A stopped at the fixed time budget; no automatic continuation.')


def required_inputs():
    paths = [DATA / n for n in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl',
                                'train1_real.npy', 'train2_real.npy')]
    paths += [REF / n for n in ('status.json', 'manifest.json', 'backbone_config.json', 'checkpoint.pt')]
    paths += [REF / f'{role}{r}_residuals.npy' for role in ('validation', 'calibration') for r in (1, 2)]
    paths += [REF / f'validation{r}_{form}_scores.npy' for r in (1, 2)
              for form in ('time', 'frequency', 'joint')]
    return {str(p.relative_to(ROOT)) for p in paths}


def verify_freeze(frozen):
    assert set(frozen['input_sha256']) == required_inputs()
    for group in ('source_sha256', 'input_sha256'):
        for relative, expected in frozen[group].items():
            path = (ROOT / relative).resolve()
            assert path.is_relative_to(ROOT) and sha(path) == expected, relative


def main():
    # The launcher owns a fresh directory and enforces TERM at290/KILL at300s.
    assert set(p.name for p in OUT.iterdir()) == {'status.json'}
    assert json.loads((OUT / 'status.json').read_text()) == {'status': 'RUNNING', 'phase': 'launch'}
    phase, last, model, restriction = 'imports', {}, None, None
    signal.signal(signal.SIGALRM, deadline)
    signal.signal(signal.SIGTERM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.001, 285 - (time.perf_counter() - START)))
    try:
        import pickle
        import shutil
        import subprocess
        from types import SimpleNamespace
        import numpy as np
        import pandas as pd
        import torch
        sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
        import context_factorial as cf
        from common import inputs
        from graph_design import COMMANDS, RestrictedMask, design

        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        phase = 'source_and_input_freeze'
        frozen = json.loads(FREEZE.read_text())
        verify_freeze(frozen)
        imported = set()
        for module in list(sys.modules.values()):
            filename = getattr(module, '__file__', None)
            if filename is None:
                continue
            path = Path(filename).resolve()
            project_source = path.is_relative_to(ROOT / 'experiments') or path.is_relative_to(ROOT / 'CATCH')
            if path.suffix == '.py' and project_source:
                imported.add(str(path.relative_to(ROOT)))
        imported |= {str(p.relative_to(ROOT)) for p in (ROOT / 'CATCH/ts_benchmark/baselines/catch').rglob('*.py')}
        imported |= {str((HERE / n).relative_to(ROOT)) for n in
                     ('graph_stage_a.py', 'graph_design.py', 'graph_run.sh', 'GRAPH_PROTOCOL.md')}
        assert imported <= set(frozen['source_sha256']), sorted(imported - set(frozen['source_sha256']))
        for relative in frozen['source_sha256']:
            destination = OUT / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
            assert sha(destination) == frozen['source_sha256'][relative]
        shutil.copyfile(FREEZE, OUT / 'input_source_freeze.json')
        for relative in frozen['input_sha256']:
            if relative.endswith('.json'):
                destination = OUT / 'source' / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
        source_digest = sha(FREEZE)
        source_commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        metadata = json.loads((REF / 'manifest.json').read_text())
        data_metadata = json.loads((DATA / 'manifest.json').read_text())
        for folder in (DATA, REF):
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        assert metadata['seed'] == 2021 and metadata['updates'] == 1152 and metadata['parameters'] == 386726720
        assert metadata['evaluation_rng_base'] == 2021 and metadata['torch_version'] == torch.__version__
        assert not metadata['attack_data_used'] and not metadata['train4_used'] and not data_metadata['train4_used']
        assert metadata['checkpoint_sha256'] == frozen['input_sha256'][str((REF / 'checkpoint.pt').relative_to(ROOT))]
        assert metadata['data_manifest_sha256'] == sha(DATA / 'manifest.json')
        assert data_metadata['fit_points'] == 393216 and data_metadata['scaler_sha256'] == sha(DATA / 'scaler.pkl')
        columns = json.loads((DATA / 'columns.json').read_text())
        base, targets = columns['base'], columns['targets']
        assert len(targets) == 15 and base[:15] == targets
        matrices, certificate, components = design(base)
        np.savez(OUT / 'graph_matrices.npz', **matrices)
        write(OUT / 'graph_certificate.json', certificate)
        with (DATA / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        assert scaler.n_features_in_ == 50 and int(scaler.n_samples_seen_) == 393216
        assert list(scaler.feature_names_in_) == columns['all']
        assert np.isfinite(scaler.var_).all() and (scaler.var_ >= 0).all() and (scaler.scale_ > 0).all()
        raw_sd = np.sqrt(scaler.var_)
        dose = 3 * raw_sd / scaler.scale_  # scale_ can be1 for a constant; it is not always the raw SD.
        real = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 2)}
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in real.values())
        lo, hi = cf.SPLITS['validation']
        assert (lo, hi) == (198656, 231424) and cf.WIDTH == WIDTH
        selected = np.linspace(0, (hi-lo)//WIDTH-1, 8, dtype=int)
        assert len(np.unique(selected)) == 8
        calibrations = [np.load(REF / f'calibration{r}_residuals.npy') for r in (1, 2)]
        assert all(x.dtype == np.float32 and x.shape == (16, WIDTH, 15) and np.isfinite(x).all()
                   for x in calibrations)
        calibration_mse = np.mean([np.square(x.astype(np.float64)).mean((0, 1)) for x in calibrations], axis=0)
        denominator = np.sqrt(calibration_mse)
        assert np.isfinite(denominator).all() and (denominator > 0).all(), 'No denominator floor or target removal.'
        np.savez(OUT / 'calibration_denominator.npz', mse=calibration_mse, rmse=denominator)
        fit_ranges, dose_rows = {}, []
        for command in COMMANDS:
            j = base.index(command)
            fit = np.concatenate([x[:196608, j] for x in real.values()])
            assert np.isfinite(fit).all()
            fit_ranges[command] = (float(fit.min()), float(fit.max()))
            dose_rows.append(dict(command=command, index=j, raw_fit_sd=float(raw_sd[j]),
                scaler_scale=float(scaler.scale_[j]), scaled_positive_dose=float(dose[j]),
                original_fit_constant=bool(raw_sd[j] == 0), scaled_fit_min=fit_ranges[command][0],
                scaled_fit_max=fit_ranges[command][1], raw_fit_mean=float(scaler.mean_[j])))
        pd.DataFrame(dose_rows).to_csv(OUT / 'doses.csv', index=False)
        config = json.loads((REF / 'backbone_config.json').read_text())
        assert config['seq_len'] == WIDTH and config['c_in'] == 50 and config['e_layers'] == 3
        assert config['affine'] == config['subtract_last'] == 0
        phase = 'load_reference'
        model, initial_digest = cf.initial_model(SimpleNamespace(**config), 'frequency')
        assert initial_digest == metadata['initial_state_sha256']
        handles = cf.strict_attention(model)
        model.load_state_dict(torch.load(REF / 'checkpoint.pt', map_location='cpu', weights_only=True))
        model.eval()
        assert all(p.requires_grad and p.grad is None for p in model.parameters())
        state_before = cf.state_digest(model)
        checks, forward_log = [], []
        (OUT / 'predictions').mkdir()

        def rng_digest():
            cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
            return dict(cpu=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
                        cuda=hashlib.sha256(cuda.cpu().numpy().tobytes()).hexdigest())

        def forward(values, rng, label):
            nonlocal last
            assert values.dtype == np.float32 and values.shape == (WIDTH, 50) and values.flags.c_contiguous
            assert np.isfinite(values).all()
            cf.seed(rng)
            last = dict(phase=phase, label=label, rng=rng, input=values.copy(),
                        cpu_rng=torch.get_rng_state().numpy(), cuda_rng=torch.cuda.get_rng_state().cpu().numpy())
            # A small on-disk fixture survives even a watchdog kill inside a CUDA call.
            np.savez(OUT / 'last_forward.pending.npz', input=last['input'], cpu_rng=last['cpu_rng'], cuda_rng=last['cuda_rng'],
                     phase=phase, label=label, rng=rng, checkpoint_sha256=metadata['checkpoint_sha256'])
            (OUT / 'last_forward.pending.npz').replace(OUT / 'last_forward.npz')
            write(OUT / 'last_forward.json', dict(phase=phase, label=label, rng=rng,
                checkpoint_sha256=metadata['checkpoint_sha256'], inference_base_scope='one fixed training seed2021'))
            before_rng = rng_digest()
            if restriction is not None:
                restriction.reset()
            tick = time.perf_counter()
            with torch.inference_mode():
                tensor = torch.from_numpy(values[None]).cuda()
                output, frequency, dc = model(tensor)
                assert all(torch.isfinite(v).all() for v in (output, frequency, dc))
                result = dict(prediction=output[0].cpu().numpy().copy(),
                    residual=(tensor-output)[0].cpu().numpy().copy(),
                    frequency=frequency[0].cpu().numpy().copy(), dc=float(dc),
                    mask=model.mask_generator.last_mask.cpu().numpy().astype(np.uint8))
            last['output'] = result
            post_rng = rng_digest()
            record = dict(label=label, rng=rng, before_rng_sha256=before_rng, after_rng_sha256=post_rng,
                          seconds=time.perf_counter()-tick)
            if restriction is not None:
                record.update(restriction.check())
            forward_log.append(record)
            result['rng'] = post_rng
            return result

        def save_prediction(name, value, values=None):
            payload = dict(prediction=value['prediction'][:, :15], residual=value['residual'][:, :15], mask=value['mask'])
            if values is not None:
                payload['input'] = values
            np.savez(OUT / 'predictions' / f'{name}.npz', **payload)

        phase = 'exact_normal_replay'
        for record in (1, 2):
            blocks = []
            for start in range(lo, hi, WIDTH):
                values = inputs(real, {}, 'existing', record, slice(start, start+WIDTH))
                actual = forward(values, 2021+record*100000+start//WIDTH, f'replay-validation{record}-{start}')
                blocks.append(actual['residual'][:, :15])
            actual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
            np.save(OUT / f'validation{record}_replay.npy', actual)
            expected = np.load(REF / f'validation{record}_residuals.npy')
            exact = bool(np.array_equal(actual, expected))
            checks.append(dict(check='normal_residual_replay', period=f'validation{record}', exact=exact,
                               max_absolute_error=float(np.max(np.abs(actual.astype(np.float64)-expected)))))
            write(OUT / 'checks.json', checks)
            assert exact, 'Exact normal replay failed; no tolerance relaxation.'
            for form, energy in cf.energies(actual).items():
                score = energy.mean(1)
                exact = bool(np.array_equal(score, np.load(REF / f'validation{record}_{form}_scores.npy')))
                checks.append(dict(check='normal_score_replay', period=f'validation{record}', scoring=form, exact=exact))
                assert exact

        phase = 'closure_preflight'
        fixture = inputs(real, {}, 'existing', 1, slice(lo, lo+WIDTH))
        ordinary = {base_rng: forward(fixture, base_rng+100000+lo//WIDTH, f'plain-{base_rng}') for base_rng in BASES}
        for graph in ('correct', 'wrong1', 'wrong2'):
            restriction = RestrictedMask(model, matrices[graph])
            for base_rng in BASES:
                rng = base_rng+100000+lo//WIDTH
                clean = forward(fixture, rng, f'{graph}-clean-{base_rng}')
                assert clean['rng'] == ordinary[base_rng]['rng'], 'Restriction changed forward RNG consumption.'
                assert np.array_equal(clean['mask'], ordinary[base_rng]['mask'] * matrices[graph])
                for block_number, block in enumerate(components[graph]):
                    outside = np.setdiff1d(np.arange(50), block)
                    changed = fixture.copy()
                    t = np.arange(WIDTH, dtype=np.float64)[:, None]
                    j = outside[None, :].astype(np.float64)
                    changed[:, outside] = (np.sin(2*np.pi*t*(j+1)/WIDTH)+.5*np.cos(6*np.pi*t/WIDTH)+j/100).astype(np.float32)
                    assert np.array_equal(changed[:, block], fixture[:, block])
                    value = forward(changed, rng, f'{graph}-outside-block{block_number}-{base_rng}')
                    exact_prediction = np.array_equal(clean['prediction'][:, block], value['prediction'][:, block])
                    exact_residual = np.array_equal(clean['residual'][:, block], value['residual'][:, block])
                    np.savez(OUT / f'closure-{graph}-{base_rng}-{block_number}.npz', clean_input=fixture,
                        changed_input=changed, protected_indices=np.array(block), clean_prediction=clean['prediction'],
                        changed_prediction=value['prediction'], clean_residual=clean['residual'], changed_residual=value['residual'])
                    checks.append(dict(check='outside_block_replacement', graph=graph, inference_base=base_rng,
                        protected_indices=[int(j) for j in block], outside_includes_all_unknown_and_padding=True,
                        prediction_exact=bool(exact_prediction), residual_exact=bool(exact_residual),
                        rng_exact=value['rng'] == clean['rng'], maximum_prediction_difference=float(np.max(
                            np.abs(value['prediction'][:, block].astype(np.float64)-clean['prediction'][:, block])))))
                    write(OUT / 'checks.json', checks)
                    assert exact_prediction and exact_residual and value['rng'] == clean['rng']
            restriction.remove(); restriction = None
            for base_rng in BASES:
                value = forward(fixture, base_rng+100000+lo//WIDTH, f'uninstalled-{graph}-{base_rng}')
                exact = all(np.array_equal(value[k], ordinary[base_rng][k]) for k in ('prediction', 'residual', 'frequency', 'mask'))
                assert exact and value['dc'] == ordinary[base_rng]['dc'] and value['rng'] == ordinary[base_rng]['rng']
                checks.append(dict(check='uninstall_restores_reference', graph=graph, inference_base=base_rng,
                                   all_outputs_exact=True, rng_exact=True))
        write(OUT / 'checks.json', checks)

        phase = 'reference_spillover'
        cases, responses = [], []
        for record in (1, 2):
            for base_rng in BASES:
                for window in selected:
                    start = lo+int(window)*WIDTH
                    rng = base_rng+record*100000+start//WIDTH
                    tag = f'validation{record}-rng{base_rng}-w{int(window):02d}'
                    values = inputs(real, {}, 'existing', record, slice(start, start+WIDTH))
                    clean = forward(values, rng, f'{tag}-clean')
                    save_prediction(f'{tag}-clean', clean, values)
                    for command in COMMANDS:
                        j = base.index(command)
                        scope = certificate['protected'][command]
                        for sign in (-1, 1):
                            changed = values.copy()
                            changed[LEFT:RIGHT, j] += sign*dose[j]
                            assert np.array_equal(changed[:, :15], values[:, :15]) and np.all(changed[:, 29:] == 0)
                            assert np.array_equal(changed[:, np.arange(50) != j], values[:, np.arange(50) != j])
                            case_id = f'{tag}-{command}-{sign:+d}'
                            value = forward(changed, rng, case_id)
                            assert value['rng'] == clean['rng']
                            save_prediction(case_id, value)
                            nonzero = bool(np.any(changed != values))
                            minimum, maximum = fit_ranges[command]
                            cases.append(dict(case_id=case_id, period=f'validation{record}', inference_base=base_rng,
                                record=record, window=int(window), absolute_start=start, rng=rng, command=command,
                                sign=sign, source_group=scope['source_group'], protected_group=scope['protected_group'],
                                scaled_requested_delta=float(sign*dose[j]), raw_requested_delta=float(sign*3*raw_sd[j]),
                                scaled_realized_delta_mean=float(np.mean(changed[LEFT:RIGHT, j].astype(np.float64)-values[LEFT:RIGHT, j])),
                                nonzero_dose=nonzero, target_inputs_exact=True, paired_rng_exact=True,
                                outside_scaled_fit_range_fraction=float(((changed[LEFT:RIGHT, j] < minimum) |
                                    (changed[LEFT:RIGHT, j] > maximum)).mean())))
                            difference = value['prediction'].astype(np.float64)-clean['prediction']
                            for target in scope['targets']:
                                rms = float(np.sqrt(np.square(difference[:, target]).mean()))
                                responses.append(dict(case_id=case_id, period=f'validation{record}', inference_base=base_rng,
                                    command=command, sign=sign, window=int(window), target=targets[target], target_index=target,
                                    source_group=scope['source_group'], protected_group=scope['protected_group'],
                                    prediction_change_rms=rms, calibration_rmse=float(denominator[target]),
                                    ratio=rms/float(denominator[target]),
                                    pre_rms=float(np.sqrt(np.square(difference[:LEFT, target]).mean())),
                                    inside_rms=float(np.sqrt(np.square(difference[LEFT:RIGHT, target]).mean())),
                                    post_rms=float(np.sqrt(np.square(difference[RIGHT:, target]).mean()))))
                    # Preserve every finished background even if the next one times out.
                    pd.DataFrame(cases).to_csv(OUT / 'cases.csv', index=False)
                    pd.DataFrame(responses).to_csv(OUT / 'target_responses.csv', index=False)
        assert len(cases) == len({r['case_id'] for r in cases}) == 256 and len(responses) == 1024
        assert len({(r['case_id'], r['target']) for r in responses}) == 1024 and len(forward_log) == 358
        phase = 'final_checks'
        gates = []
        for record in (1, 2):
            for base_rng in BASES:
                rows = [r for r in responses if r['period'] == f'validation{record}' and r['inference_base'] == base_rng]
                case_rows = [r for r in cases if r['period'] == f'validation{record}' and r['inference_base'] == base_rng]
                assert len(rows) == 256 and len(case_rows) == 64
                hit = sum(r['ratio'] >= .10 for r in rows)
                directions = {g: any(r['nonzero_dose'] and r['source_group'] == g for r in case_rows) for g in ('TC', 'LC_FC')}
                gates.append(dict(period=f'validation{record}', inference_base=base_rng, target_cases=256,
                    ratio_at_least_point10=hit, fraction=hit/256, nonzero_directions=directions,
                    passed=hit >= 64 and all(directions.values())))
        state_after = cf.state_digest(model)
        assert state_before == state_after and all(p.requires_grad and p.grad is None for p in model.parameters())
        checks.append(dict(check='fixed_model', before_sha256=state_before, after_sha256=state_after,
                           gradients_none=True, requires_grad_unchanged=True, optimizer_updates=0))
        verify_freeze(frozen)
        assert sha(FREEZE) == source_digest
        write(OUT / 'checks.json', checks)
        pd.DataFrame(forward_log).to_csv(OUT / 'forward_log.csv', index=False)
        write(OUT / 'gate.json', dict(decision='ELIGIBLE_FOR_SEPARATE_TRAINING_REVIEW' if all(r['passed'] for r in gates) else 'STOP',
            all_four_cells_pass=all(r['passed'] for r in gates), cells=gates,
            meaning='Functional-spillover entrance only; no trained-graph utility claim or automatic fit.'))
        for handle in handles:
            handle.remove()
        products = {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()
                    and not p.is_relative_to(OUT / 'source') and p.name != 'status.json'}
        write(OUT / 'manifest.json', dict(training_seed=2021, inference_bases=BASES, selected_validation_windows=selected.tolist(),
            training_updates=0, graph_fits=0, threshold_updates=0, attack_data_used=False, train3_used=False, train4_used=False,
            input_source_freeze_sha256=source_digest, checkpoint_sha256=metadata['checkpoint_sha256'],
            input_sha256=frozen['input_sha256'], source_sha256=frozen['source_sha256'], output_sha256=products,
            state_sha256_before=state_before, state_sha256_after=state_after, source_and_inputs_unchanged=True,
            forward_calls=len(forward_log), cases=256, target_cases=1024, paired_RNG_formula='base+record*100000+absolute_start//2048',
            elapsed_seconds=time.perf_counter()-START, gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
            python=sys.version, numpy=np.__version__, pandas=pd.__version__, source_commit=source_commit,
            initial_budget_seconds=300, deadline_stop_seconds=285))
        write(OUT / 'status.json', dict(status='COMPLETED', gate_passed=all(r['passed'] for r in gates),
                                      elapsed_seconds=time.perf_counter()-START))
        signal.setitimer(signal.ITIMER_REAL, 0)
        print((OUT / 'gate.json').read_text(), flush=True)
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        # Never copy1.55GB model weights during deadline cleanup: the immutable
        # checkpoint hash plus last input/RNG identify the fixed model exactly.
        if 'np' in locals() and last.get('output'):
            np.savez(OUT / 'failed_last_output.npz', **{k:v for k, v in last['output'].items() if k != 'rng'})
        if 'forward_log' in locals():
            pd.DataFrame(forward_log).to_csv(OUT / 'forward_log.csv', index=False)
        if 'cases' in locals():
            pd.DataFrame(cases).to_csv(OUT / 'cases.csv', index=False)
            pd.DataFrame(responses).to_csv(OUT / 'target_responses.csv', index=False)
        if 'checks' in locals():
            write(OUT / 'checks.json', checks)
        write(OUT / 'status.json', dict(status='FAILED', phase=phase, traceback=traceback.format_exc(),
            elapsed_seconds=time.perf_counter()-START, automatic_continuation=False))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not disable integrity assertions with python -O.'
    main()
