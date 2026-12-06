"""Stage 1 only: frozen LOO predictions, paired conditional q90 scale heads."""
import argparse
import contextlib
import hashlib
import io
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

# Set before importing either numerical library; this entry point never uses CUDA.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '4'
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = 'results/relations/normal-data-2021'
LOO = 'results/evidence_paths/path-ridge-v1'
FIT_END, SEED, EPOCHS, BATCH, ROLL = 196608, 2021, 12, 1024, 2048
Q, Q_FLOOR, OUTPUT_FLOOR, DEADLINE = .9, 1e-6, .05, 1140
PERIODS = {f'{role}{r}': (r, a, b) for role, a, b in
           [('validation', 198656, 231424), ('calibration', 233472, 266240)]
           for r in (1, 2)}
PERIODS['train3'] = (3, 0, 124928)
NONCAL = ('validation1', 'validation2', 'train3')
ARMS = ('constant', 'real', 'rolled')
SOURCE_PATHS = [f'experiments/reopen/{name}' for name in
                ('scale_pilot.py', 'scale.sbatch', 'SCALE_PROTOCOL.md')]
SOURCE_PATHS += ['experiments/evidence_paths/path_ridge.py',
                 'experiments/evidence_paths/RIDGE_PROTOCOL.md', 'pyproject.toml', 'uv.lock']
INPUT_PATHS = [f'{DATA}/{name}' for name in
               ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl',
                'train1_real.npy', 'train2_real.npy', 'train3_real.npy')]
INPUT_PATHS += [f'{LOO}/{name}' for name in
                ('status.json', 'manifest.json', 'model.npz', 'thresholds.json')]
INPUT_PATHS += [f'{LOO}/{period}_{suffix}.npy'
                for period in PERIODS for suffix in ('residuals', 'scores')]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def verify_freeze(root, freeze):
    for group, required in [('source_sha256', SOURCE_PATHS), ('input_sha256', INPUT_PATHS)]:
        assert set(freeze[group]) == set(required), f'Unexpected/missing {group} paths'
        for name, digest in freeze[group].items():
            assert sha(root / name) == digest, f'Hash changed: {name}'
    assert sha(Path(__file__)) == freeze['source_sha256']['experiments/reopen/scale_pilot.py']


def budget(started):
    if time.perf_counter() - started >= DEADLINE:
        raise TimeoutError('19-minute internal limit reached; retain partial artifacts and stop.')


def interrupted(signum, _frame):
    raise RuntimeError(f'Interrupted by signal {signum}; this run must not be resumed in place.')


class ScaleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, 32), nn.ReLU(), nn.Linear(32, 32),
                                 nn.ReLU(), nn.Linear(32, 15))

    def forward(self, context):
        return F.softplus(self.net(context)).clamp_min(OUTPUT_FLOOR)


def context_for(x, rolled):
    # Deliberately exclude every target, not just the output's own target.
    context = np.array(x[:, 15:29], dtype=np.float32, order='C', copy=True)
    return np.roll(context, ROLL, axis=0) if rolled else context


def residuals(x, model):
    # Match path_ridge.py's float64 conversion and 8192-row BLAS calls exactly.
    blocks = []
    for start in range(0, len(x), 8192):
        block = x[start:start + 8192]
        values = np.asarray(block[:, :29], dtype=np.float64)
        prediction = values @ model['coefficient'] + model['intercept']
        blocks.append(np.asarray(block[:, :15], dtype=np.float64) - prediction)
    result = np.concatenate(blocks)
    assert np.isfinite(result).all()
    return result


def pinball(prediction, response):
    difference = response - prediction
    return torch.maximum(Q * difference, (Q - 1) * difference)


@torch.inference_mode()
def validation_loss(model, contexts, responses, progress):
    total, count = 0., 0
    for record, (context, response) in enumerate(zip(contexts, responses), 1):
        for start in range(0, len(context), BATCH):
            progress.update(stage='validation', validation_record=record, validation_start=start)
            loss = pinball(model(context[start:start + BATCH]), response[start:start + BATCH])
            assert torch.isfinite(loss).all()
            # Accumulate float32 element losses in float64, same rule for both arms.
            total += float(loss.double().sum()); count += loss.numel()
    return total / count


@torch.inference_mode()
def scales(model, context, fit_q90):
    value = np.concatenate([model(torch.from_numpy(context[start:start + BATCH])).numpy()
                            for start in range(0, len(context), BATCH)])
    result = value.astype(np.float64) * fit_q90
    assert np.isfinite(result).all() and np.all(result >= OUTPUT_FLOOR * fit_q90)
    return result


def fit_head(arm, fit_x, fit_response, validation_x, validation_response,
             initial, out, started, progress):
    folder = out / arm
    folder.mkdir()
    model = ScaleHead().cpu(); model.load_state_dict(initial)
    assert state_sha(model.state_dict()) == state_sha(initial)
    assert all(p.device.type == 'cpu' for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    # Restart this RNG for each arm; context alignment is the only training difference.
    rng = np.random.default_rng(SEED)
    context = torch.from_numpy(fit_x)
    response = torch.from_numpy(fit_response)
    val_x = [torch.from_numpy(x) for x in validation_x]
    val_y = [torch.from_numpy(y) for y in validation_response]
    best, best_epoch, history, indices = float('inf'), None, [], None
    progress.update(stage='training_start', arm=arm, epoch=0, batch=None)
    try:
        for epoch in range(1, EPOCHS + 1):
            budget(started); epoch_started = time.perf_counter()
            order = rng.permutation(len(context))
            model.train(); total, count = 0., 0
            for start in range(0, len(order), BATCH):
                budget(started)
                progress.update(stage='training', arm=arm, epoch=epoch, batch=start // BATCH)
                indices = torch.from_numpy(order[start:start + BATCH])
                optimizer.zero_grad(set_to_none=True)
                loss = pinball(model(context[indices]), response[indices]).mean()
                assert torch.isfinite(loss), f'Nonfinite loss: {progress}'
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all()
                           for p in model.parameters()), f'Nonfinite gradient: {progress}'
                optimizer.step()
                assert all(torch.isfinite(p).all() for p in model.parameters())
                total += float(loss.detach()) * len(indices); count += len(indices)
            model.eval()
            value = validation_loss(model, val_x, val_y, progress)
            if value < best:  # Strict comparison: ties retain the earlier epoch.
                best, best_epoch = value, epoch
                selected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
                torch.save(dict(state_dict=selected, arm=arm, seed=SEED, epoch=epoch,
                                validation_pinball=value, initial_state_sha256=state_sha(initial)),
                           folder / 'selected.pt')
            row = dict(arm=arm, epoch=epoch, updates=epoch * (2 * FIT_END // BATCH),
                       train_pinball=total / count, validation_pinball=value,
                       order_sha256=array_sha(order), selected_epoch=best_epoch,
                       epoch_seconds=time.perf_counter() - epoch_started)
            history.append(row)
            pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
            torch.save(dict(state_dict=model.state_dict(), optimizer_state=optimizer.state_dict(),
                            epoch=epoch, arm=arm, seed=SEED), folder / 'last.pt')
            write(out / 'progress.json', dict(**progress, elapsed_seconds=time.perf_counter() - started))
            print(json.dumps(row), flush=True)
    except Exception:
        # Capture this batch/state only on failure; never resume or change numerics automatically.
        if progress['stage'] == 'validation':
            r, a = progress['validation_record'] - 1, progress['validation_start']
            failed_x, failed_y = val_x[r][a:a + BATCH], val_y[r][a:a + BATCH]
        else:
            failed_x = context[indices] if indices is not None else None
            failed_y = response[indices] if indices is not None else None
        try:
            torch.save(dict(state_dict=model.state_dict(), optimizer_state=optimizer.state_dict(),
                gradients={name: p.grad for name, p in model.named_parameters()},
                seed=SEED, progress=dict(progress), training_batch_indices=indices,
                batch_context=failed_x, batch_response=failed_y,
                numpy_rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state(),
                traceback=traceback.format_exc()), folder / 'failed_state.pt')
        except Exception as save_error:
            print(f'Could not save failed_state.pt: {save_error}', file=sys.stderr, flush=True)
        raise
    model.load_state_dict(selected); model.eval()
    selection = dict(arm=arm, seed=SEED, selected_epoch=best_epoch,
                     validation_pinball=best, total_epochs=EPOCHS,
                     total_updates=EPOCHS * (2 * FIT_END // BATCH),
                     initial_state_sha256=state_sha(initial), selected_state_sha256=state_sha(selected),
                     batch_order_sha256=[row['order_sha256'] for row in history])
    write(folder / 'selection.json', selection)
    return model, selection


def alarm_summary(score, threshold):
    alarm = score > threshold
    transitions = np.diff(np.r_[False, alarm, False].astype(np.int8))
    starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    lengths = stops - starts
    return dict(points=len(score), threshold=threshold, mean_score=float(score.mean()),
                alarm_points=int(alarm.sum()), normal_fpr=float(alarm.mean()),
                alarm_episodes=len(starts), alarm_episodes_per_hour=len(starts) * 3600 / len(score),
                longest_alarm_episode_seconds=int(lengths.max()) if len(lengths) else 0)


def gate(normal_rows):
    values = {(r['arm'], r['period']): r['normal_fpr'] for r in normal_rows}
    worst = {arm: max(values[arm, p] for p in NONCAL) for arm in ('original', *ARMS)}
    checks = [dict(check=f'{p}_fpr_at_most_2pct', value=values['real', p], limit=.02,
                   passed=values['real', p] <= .02) for p in NONCAL]
    checks.append(dict(check='worst_no_higher_than_original_loo', value=worst['real'],
                       limit=worst['original'], passed=worst['real'] <= worst['original']))
    for control in ('constant', 'rolled'):
        gain = (worst[control] - worst['real']) / worst[control] if worst[control] > 0 else None
        checks.append(dict(check=f'worst_relative_improvement_over_{control}', value=gain,
                           minimum=.2, passed=gain is not None and gain >= .2))
    return dict(stage=1, stage1_pass=all(row['passed'] for row in checks),
                decision='PROCEED_TO_FROZEN_PROBES' if all(row['passed'] for row in checks) else 'STOP',
                candidate='real', noncalibration_periods=NONCAL, worst_fpr=worst, checks=checks,
                stage2_run=False, interpretation='Exploratory resource gate, not a significance test.')


def main(args):
    root, out = args.root.resolve(), args.root.resolve() / args.out
    out.mkdir(parents=True, exist_ok=False)
    started, progress = time.perf_counter(), dict(stage='freeze')
    write(out / 'status.json', dict(status='RUNNING', stage=1))
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(signum, interrupted)
    try:
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True); torch.manual_seed(SEED)
        freeze_path = root / 'experiments/reopen/SCALE_FREEZE.json'
        freeze_digest = sha(freeze_path)
        freeze = json.loads(freeze_path.read_text())
        verify_freeze(root, freeze)
        shutil.copy2(freeze_path, out / 'input_source_freeze.json')
        for name in SOURCE_PATHS:
            destination = out / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, destination)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            np.show_config()
        runtime = dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
                       pandas=pd.__version__, numpy_build=buffer.getvalue(), cpu_threads=4,
                       torch_interop_threads=1, cuda_used=False,
                       source_commit=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                                             text=True).strip(),
                       slurm_job_id=os.environ.get('SLURM_JOB_ID'))
        write(out / 'runtime.json', runtime)
        config = dict(seed=SEED, arms=ARMS, hidden_widths=[32, 32], activation='ReLU',
                      output='clamp_min(softplus(logit), 0.05) * fit_q90', parameters=2031,
                      q=Q, fit_q90_floor=Q_FLOOR, relative_output_floor=OUTPUT_FLOOR,
                      optimizer='Adam', learning_rate=.001, epochs=EPOCHS, batch_size=BATCH,
                      updates_per_neural_arm=4608, roll=ROLL, roll_scope='each segment separately',
                      validation_selection='minimum pooled mean pinball; earliest tie',
                      threshold='pooled calibration1+2 q99 once per arm; strict greater-than alarm',
                      fit_segments={'1': [0, FIT_END], '2': [0, FIT_END]}, periods=PERIODS,
                      context_columns=list(range(15, 29)), residual_blas_block=8192,
                      inference_batch=BATCH, internal_deadline_seconds=DEADLINE,
                      slurm_hard_limit_seconds=1200, memory_limit_gib=8, train4_used=False,
                      attack_data_used=False, atlas_read=False, online_residual_update=False,
                      support_rejection=False, scaler_refit=False, loo_refit=False)
        write(out / 'config.json', config)
        data, baseline = root / DATA, root / LOO
        for folder in (data, baseline):
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        columns = json.loads((data / 'columns.json').read_text())
        targets, base = columns['targets'], columns['base']
        assert len(targets) == 15 and len(base) == 29 and base[:15] == targets
        data_meta, loo_meta = [json.loads((folder / 'manifest.json').read_text())
                               for folder in (data, baseline)]
        assert data_meta['fit_points'] == 2 * FIT_END and not data_meta['train4_used']
        assert loo_meta['fit_examples'] == 2 * FIT_END and not loo_meta['scaler_refit']
        assert loo_meta['target_names'] == targets and loo_meta['input_names'] == base
        assert loo_meta['periods'] == {name: list(span) for name, span in PERIODS.items()}
        assert not loo_meta['attack_data_used'] and not loo_meta['train4_used']
        for name in [f'{DATA}/{item}' for item in
                     ['columns.json', 'manifest.json', 'scaler.pkl',
                      'train1_real.npy', 'train2_real.npy', 'train3_real.npy']]:
            assert freeze['input_sha256'][name] == loo_meta['data_hashes'][name]
        real = {r: np.load(data / f'train{r}_real.npy', mmap_mode='r', allow_pickle=False) for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 50 for x in real.values())
        with np.load(baseline / 'model.npz', allow_pickle=False) as saved:
            model = {key: saved[key].copy() for key in ('coefficient', 'intercept', 'fit_examples')}
        assert model['coefficient'].shape == (29, 15) and model['coefficient'].dtype == np.float64
        assert model['intercept'].shape == (15,) and model['intercept'].dtype == np.float64
        assert int(model['fit_examples']) == 2 * FIT_END
        assert np.array_equal(np.diag(model['coefficient'][:15]), np.zeros(15))
        assert all(np.isfinite(v).all() for v in model.values())
        progress['stage'] = 'exact_loo_replay'
        errors, original, contexts, checks = {}, {}, {}, []
        for period, (r, a, b) in PERIODS.items():
            budget(started); progress['period'] = period; x = real[r][a:b]
            assert len(x) == b - a and np.isfinite(x[:, :29]).all()
            error = residuals(x, model)
            saved = np.load(baseline / f'{period}_residuals.npy', allow_pickle=False)
            score = np.square(error).mean(1)
            saved_score = np.load(baseline / f'{period}_scores.npy', allow_pickle=False)
            if not (error.dtype == saved.dtype == np.float64 and np.array_equal(error, saved)
                    and np.array_equal(score, saved_score)):
                np.savez(out / 'failed_loo_replay.npz', period=np.asarray(period),
                         actual_residuals=error, expected_residuals=saved,
                         actual_scores=score, expected_scores=saved_score)
                raise AssertionError(f'LOO replay is not exact: {period}; retained actual/expected arrays.')
            error.setflags(write=False); errors[period], original[period] = error, score
            contexts[period] = {arm: context_for(x, arm == 'rolled') for arm in ('real', 'rolled')}
            np.save(out / f'{period}_loo_residuals.npy', error)
            np.save(out / f'{period}_loo_scores.npy', score)
            checks.append(dict(check='loo_residual_and_score_exact', period=period, exact=True,
                               residual_array_sha256=array_sha(error)))
        old_threshold = float(json.loads((baseline / 'thresholds.json').read_text())['time'])
        assert old_threshold == float(np.quantile(np.concatenate([original[f'calibration{r}'] for r in (1, 2)]), .99))
        checks.append(dict(check='original_loo_q99_exact', exact=True))
        write(out / 'checks.json', checks)

        progress['stage'] = 'fit_responses'
        fit_error = np.concatenate([residuals(real[r][:FIT_END], model) for r in (1, 2)])
        raw_q90 = np.quantile(np.abs(fit_error), Q, axis=0)
        fit_q90 = np.maximum(raw_q90, Q_FLOOR)
        fit_response = np.asarray(np.abs(fit_error) / fit_q90, dtype=np.float32, order='C')
        assert fit_response.shape == (2 * FIT_END, 15) and np.isfinite(fit_response).all()
        pd.DataFrame([dict(target=target, raw_fit_q90=raw_q90[j], fit_q90=fit_q90[j],
                           floor_applied=bool(raw_q90[j] < Q_FLOOR), output_floor=OUTPUT_FLOOR * fit_q90[j],
                           represented_float32_output_floor=float(np.float32(OUTPUT_FLOOR)) * fit_q90[j])
                      for j, target in enumerate(targets)]).to_csv(out / 'fit_scales.csv', index=False)
        np.save(out / 'fit_q90.npy', fit_q90)
        fit_response_digest = array_sha(fit_response)
        del fit_error
        val_response = [np.asarray(np.abs(errors[f'validation{r}']) / fit_q90, dtype=np.float32, order='C')
                        for r in (1, 2)]
        initial_model = ScaleHead().cpu()
        assert sum(p.numel() for p in initial_model.parameters()) == 2031
        initial = {name: value.detach().clone() for name, value in initial_model.state_dict().items()}
        torch.save(initial, out / 'initial.pt')
        heads, selections = {}, {}
        for arm in ('real', 'rolled'):
            fit_x = np.concatenate([context_for(real[r][:FIT_END], arm == 'rolled') for r in (1, 2)])
            assert np.isfinite(fit_x).all()
            heads[arm], selections[arm] = fit_head(arm, fit_x, fit_response,
                [contexts[f'validation{r}'][arm] for r in (1, 2)], val_response,
                initial, out, started, progress)
            del fit_x
        assert selections['real']['batch_order_sha256'] == selections['rolled']['batch_order_sha256']
        checks.append(dict(check='paired_initialization_and_batch_orders', exact=True,
                           initial_state_sha256=state_sha(initial)))

        progress['stage'] = 'target_exclusion_fixtures'
        fixture = np.array(real[1][:4096], copy=True)
        for arm in ('real', 'rolled'):
            reference = scales(heads[arm], context_for(fixture, arm == 'rolled'), fit_q90)
            for j in range(16):
                changed = fixture.copy()
                changed[:, j if j < 15 else slice(0, 15)] += np.float32(7)
                value = scales(heads[arm], context_for(changed, arm == 'rolled'), fit_q90)
                assert np.array_equal(value, reference)
                checks.append(dict(check='scale_target_exclusion', arm=arm,
                                   changed_target=targets[j] if j < 15 else 'all15', exact=True))
        checks.append(dict(check='constant_scale_target_exclusion', exact=True,
                           reason='fit-only 15-vector; accepts no deployment target values'))

        progress['stage'] = 'normal_scoring'
        scores, scale_rows = {}, []
        for arm in ARMS:
            budget(started); folder = out / arm; folder.mkdir(exist_ok=True)
            scores[arm] = {}
            for period, error in errors.items():
                value = (np.broadcast_to(fit_q90, error.shape).copy() if arm == 'constant'
                         else scales(heads[arm], contexts[period][arm], fit_q90))
                score = np.square(error / value).mean(1)
                assert np.isfinite(score).all()
                scores[arm][period] = score
                np.save(folder / f'{period}_scales.npy', value)
                np.save(folder / f'{period}_scores.npy', score)
                quantiles = np.quantile(value, [0, .01, .1, .5, .9, .99, 1], axis=0)
                for j, target in enumerate(targets):
                    row = dict(arm=arm, period=period, target=target, points=len(value),
                               mean=float(value[:, j].mean()), std=float(value[:, j].std()),
                               fraction_at_floor=float((value[:, j] ==
                                   float(np.float32(OUTPUT_FLOOR)) * fit_q90[j]).mean()))
                    row.update({key: float(quantiles[k, j]) for k, key in enumerate(
                                ('min', 'q01', 'q10', 'median', 'q90', 'q99', 'max'))})
                    scale_rows.append(row)
        thresholds = {'original': old_threshold}
        thresholds.update({arm: float(np.quantile(np.concatenate(
            [scores[arm][f'calibration{r}'] for r in (1, 2)]), .99)) for arm in ARMS})
        normal_rows, mse_rows = [], []
        for arm, period_scores in [('original', original), *scores.items()]:
            for period, score in period_scores.items():
                normal_rows.append(dict(arm=arm, period=period, **alarm_summary(score, thresholds[arm])))
                # Each arm uses the same immutable residual; this is an invariant, not an accuracy gain.
                mse, bias = np.square(errors[period]).mean(0), errors[period].mean(0)
                mse_rows.extend(dict(arm=arm, period=period, target=target, points=len(score),
                                     normalized_mse=float(mse[j]), normalized_bias=float(bias[j]))
                                for j, target in enumerate(targets))
        for check in checks:
            if check['check'] == 'loo_residual_and_score_exact':
                assert array_sha(errors[check['period']]) == check['residual_array_sha256']
        checks.append(dict(check='prediction_residuals_unchanged_for_all_arms', exact=True))
        tables = {'normal.csv': normal_rows, 'channel_mse.csv': mse_rows, 'scale_distribution.csv': scale_rows}
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(out / name, index=False)
        write(out / 'thresholds.json', dict(score='mean15_squared_residual_divided_by_scale',
                                           original_score='mean15_squared_residual',
                                           calibration='pooled calibration1+2', quantile=.99, values=thresholds))
        write(out / 'checks.json', checks)
        decision = gate(normal_rows); write(out / 'gate.json', decision)
        progress['stage'] = 'final_integrity'
        budget(started); verify_freeze(root, freeze)
        assert sha(freeze_path) == freeze_digest
        write(out / 'manifest.json', dict(status='COMPLETED', stage=1, candidate='real',
            stage1_pass=decision['stage1_pass'], stage2_run=False, fit_points=2 * FIT_END,
            targets=targets, context_names=base[15:29], periods=PERIODS, selections=selections,
            fit_response_sha256=fit_response_digest, initial_state_sha256=state_sha(initial),
            source_sha256=freeze['source_sha256'], input_sha256=freeze['input_sha256'],
            freeze_sha256=freeze_digest, runtime=runtime, normal_only=True, train4_used=False,
            attack_data_used=False, atlas_read=False, cpu_only=True, loo_refit=False,
            prediction_mse_unchanged=True, output_rows={name: len(rows) for name, rows in tables.items()},
            output_sha256={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
                           if p.is_file() and p.name not in ('status.json', 'manifest.json')},
            elapsed_seconds=time.perf_counter() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        write(out / 'status.json', dict(status='COMPLETED', stage=1, stage1_pass=decision['stage1_pass'],
                                        elapsed_seconds=time.perf_counter() - started))
        print(json.dumps(dict(status='COMPLETED', gate=decision)), flush=True)
    except Exception:
        write(out / 'status.json', dict(status='FAILED', stage=1, progress=progress,
            elapsed_seconds=time.perf_counter() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    assert __debug__, 'Do not bypass integrity checks with python -O.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=Path('results/reopen/conditional-scale-v1'))
    parser.add_argument('--list-freeze-paths', action='store_true', help='Print required relative paths; do not run.')
    args = parser.parse_args()
    if args.list_freeze_paths:
        print(json.dumps(dict(source_sha256=SOURCE_PATHS, input_sha256=INPUT_PATHS), indent=2))
    else:
        main(args)
