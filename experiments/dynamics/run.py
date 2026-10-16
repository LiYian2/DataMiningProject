"""Normal-only paired experiment: self forecast, correction and contextual residual."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/relations'))
from common import DATA, SPLITS, WIDTH, load_arrays, period_segments, sha, write_json
from diagnose_gdn import SelfOnlyGDN
from train_gdn import histories, residuals
from model import ContextBranch, MODES, TARGET_ROWS, COMMAND_COLS

OUT = ROOT / 'results/dynamics/self-cross-v2-2021'
SELF = ROOT / 'results/relations/gdn-diagnosis-2021'
CONFIG = dict(seed=2021, epochs=10, batch=256, lr=.001, prior_strength=.1,
              context_columns=list(range(15, 29)), durations=[8, 128, 512],
              branch_parameters=9546, topk=3, label_data_used=False, train4_used=False)


def context_history(values, indices):
    return histories(values, indices)[:, 15:29].contiguous()


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def predict_context(model, values, a, b):
    model.eval()
    absolute, correction = [], []
    with torch.inference_mode():
        for start in range(a, b, 1024):
            indices = torch.arange(start, min(start+1024, b), device=values.device)
            first, second = model(context_history(values, indices))
            assert torch.isfinite(first).all() and torch.isfinite(second).all()
            absolute.append(first.cpu().numpy())
            correction.append(second.cpu().numpy())
    return (np.ascontiguousarray(np.concatenate(absolute)),
            np.ascontiguousarray(np.concatenate(correction)))


def errors_for(actual, self_error, absolute, correction):
    # Preserve the old self residual exactly. Correct it in float64, consistently
    # for normal data, replay and interventions, rather than round a new forecast.
    return dict(self=self_error, cross=np.ascontiguousarray(actual-absolute),
                corrected=np.ascontiguousarray(self_error.astype(np.float64)-correction))


def score_forms(errors, reference):
    energy = {k: np.square(v.astype(np.float64)) for k, v in errors.items()}
    scores = {k: v.mean(1) for k, v in energy.items()}
    own = energy['self'] / reference['self']
    cross = energy['cross'] / reference['cross']
    use_cross = cross.mean(1) > own.mean(1)
    energy['dual'] = np.where(use_cross[:, None], cross, own)
    scores['dual'] = energy['dual'].mean(1)
    assert np.array_equal(scores['dual'], np.maximum(own.mean(1), cross.mean(1)))
    return scores, energy


def summarize_normal(all_errors, folder, mode):
    reference = {key: float(np.quantile(np.concatenate([
        np.square(all_errors[f'validation{r}'][key].astype(np.float64)).mean(1)
        for r in (1, 2)]), .99)) for key in ('self', 'cross')}
    assert min(reference.values()) > 1e-12, 'Degenerate reference scale'
    scored = {role: score_forms(errors, reference)[0] for role, errors in all_errors.items()}
    limits = {key: float(np.quantile(np.r_[scored['calibration1'][key],
                                          scored['calibration2'][key]], .99))
              for key in ('self', 'cross', 'corrected', 'dual')}
    rows = []
    for role, forms in scored.items():
        for form, score in forms.items():
            alarm = score > limits[form]
            rows.append(dict(model=mode, period=role, scoring=form, points=len(score),
                             normal_fpr=float(alarm.mean()), threshold=limits[form],
                             mean_score=float(score.mean()),
                             alarm_episodes_per_hour=float(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()
                                                           / (len(alarm)/3600))))
            np.save(folder / f'{role}_{form}_scores.npy', score)
        for form, error in all_errors[role].items():
            if form != 'self':
                np.save(folder / f'{role}_{form}_residuals.npy', error)
    write_json(folder / 'calibration.json', dict(reference=reference, thresholds=limits))
    return reference, limits, rows


def preflight(self_model, values, columns):
    fixture = torch.arange(60*50, device=values.device).reshape(60, 50).float()
    index = torch.tensor([10], device=values.device)
    assert torch.equal(context_history(fixture, index)[0], fixture[5:10, 15:29].T)
    changed = fixture.clone()
    changed[10:] += 10000
    assert torch.equal(context_history(fixture, index), context_history(changed, index))
    fixture = histories(values, torch.arange(100, 108, device=values.device))
    changed = fixture.clone()
    changed[:, 15:] += 10
    with torch.inference_mode():
        assert torch.equal(self_model(fixture)[:, :15], self_model(changed)[:, :15])
    assert [columns[i] for i in TARGET_ROWS] == [f'P1_{v}Z' for v in
        ('FCV01', 'FCV02', 'FCV03', 'LCV01', 'PCV01', 'PCV02')]
    assert [columns[15+i] for i in COMMAND_COLS] == [columns[i][:-1]+'D' for i in TARGET_ROWS]
    checks, initial_hashes = [], []
    for mode in MODES:
        torch.manual_seed(CONFIG['seed'])
        model = ContextBranch(mode).to(values.device)
        initial_hashes.append(state_hash(model))
        assert sum(p.numel() for p in model.parameters()) == CONFIG['branch_parameters']
        absolute, correction = model(fixture[:, 15:29].contiguous())
        assert torch.count_nonzero(correction) == 0
        weights, allowed = model.graph()
        assert (allowed.sum(1) == (14 if mode == 'dense' else 3)).all()
        assert torch.count_nonzero(weights[~allowed]) == 0
        loss = absolute.square().mean() + (correction-1).square().mean() + .1*model.prior_loss()
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                           for p in model.parameters())
        checks.append(dict(mode=mode, parameters=CONFIG['branch_parameters'],
                           active_edges_per_target=int(allowed.sum(1)[0]),
                           zero_initial_correction=True, finite_forward_gradient=True))
    assert len(set(initial_hashes)) == 1
    return dict(checks=checks, paired_initial_hash=initial_hashes[0],
                causal_history=True, self_context_invariant=True, documented_mapping=True)


def case_rows(errors, baseline, reference, limits, meta, channel, mode, localizable=True):
    scores, energy = score_forms(errors, reference)
    clean_scores, _ = score_forms(baseline, reference)
    rows = []
    for form, score in scores.items():
        alarm, old = score > limits[form], clean_scores[form] > limits[form]
        new = alarm & ~old
        rank = np.argsort(-energy[form].mean(0), kind='stable')
        rows.append(dict(meta, model=mode, scoring=form, coverage=float(alarm.mean()),
                         new_alarm_coverage=float(new.mean()), baseline_coverage=float(old.mean()),
                         onset5_new_coverage=float(new[:5].mean()),
                         interior_new_coverage=float(new[5:].mean()),
                         hit=bool(alarm.any()), paired_position_rank=int(np.flatnonzero(rank == channel)[0]+1),
                         top_target=int(rank[0]),
                         target_hit1=bool(rank[0] == channel) if localizable else None,
                         target_hit3=bool(channel in rank[:3]) if localizable else None,
                         joint_hit1=bool(alarm.any() and rank[0] == channel) if localizable else None,
                         joint_hit3=bool(alarm.any() and channel in rank[:3]) if localizable else None))
    return rows


def interventions(models, calibrations, self_model, real, scaler, columns, device):
    selected = np.linspace(0, len(real[3])//WIDTH-1, 8, dtype=int)
    shift_rows, semantic_rows, invariance = [], [], []
    for window in selected:
        for length in CONFIG['durations']:
            lo = int(window*WIDTH + (WIDTH-length)//2)
            clean = np.array(real[3][lo-5:lo+length], order='C')
            clean_tensor = torch.from_numpy(clean).to(device)
            self_clean = residuals(self_model, clean_tensor, 5, len(clean))
            predictions = {m: predict_context(net, clean_tensor, 5, len(clean)) for m, net in models.items()}
            for channel in range(15):
                for sign in (-1, 1):
                    changed = clean.copy()
                    changed[5:, channel] += sign*3
                    tensor = torch.from_numpy(changed).to(device)
                    self_changed = residuals(self_model, tensor, 5, len(changed))
                    raw = changed[5:, channel]*scaler.scale_[channel] + scaler.mean_[channel]
                    meta = dict(window=int(window), target=columns[channel], channel=channel,
                                sign=sign, duration=length, standardized_delta=sign*3,
                                out_of_valve_bounds_fraction=float(((raw<0)|(raw>100)).mean())
                                if channel in TARGET_ROWS else None)
                    for mode, net in models.items():
                        absolute, correction = predictions[mode]
                        if window == selected[0] and length == 8 and sign == 1:
                            actual = predict_context(net, tensor, 5, len(changed))
                            assert all(np.array_equal(a, b) for a, b in zip(actual, predictions[mode]))
                            invariance.append(dict(mode=mode, shifted_target=columns[channel], max_difference=0))
                        clean_error = errors_for(clean[5:, :15], self_clean, absolute, correction)
                        changed_error = errors_for(changed[5:, :15], self_changed, absolute, correction)
                        ref, lim = calibrations[mode]
                        shift_rows.extend(case_rows(changed_error, clean_error, ref, lim, meta, channel, mode))
        length = 128
        lo = int(window*WIDTH + (WIDTH-length)//2)
        clean = np.array(real[3][lo-5:lo+length], order='C')
        clean_tensor = torch.from_numpy(clean).to(device)
        self_clean = residuals(self_model, clean_tensor, 5, len(clean))
        predictions = {m: predict_context(net, clean_tensor, 5, len(clean)) for m, net in models.items()}
        for channel, source in zip(TARGET_ROWS, COMMAND_COLS):
            command = source + 15
            raw = clean[5:, [channel, command]].astype(np.float64)*scaler.scale_[[channel, command]] + scaler.mean_[[channel, command]]
            for sign in (-1, 1):
                margin = float(raw.min() if sign < 0 else (100-raw).min())
                delta = sign * min(1., max(0., margin)*.5)
                for kind in ('position_only', 'command_only', 'coordinated'):
                    changed = clean.copy()
                    altered = [channel] if kind == 'position_only' else [command] if kind == 'command_only' else [channel, command]
                    for j in altered:
                        changed[5:, j] += delta/scaler.scale_[j]
                    actual_raw = changed[5:, [channel, command]].astype(np.float64)*scaler.scale_[[channel, command]] + scaler.mean_[[channel, command]]
                    if delta != 0:
                        assert actual_raw.min() >= -1e-4 and actual_raw.max() <= 100+1e-4
                    tensor = torch.from_numpy(changed).to(device)
                    self_changed = residuals(self_model, tensor, 5, len(changed))
                    if kind == 'command_only':
                        assert np.array_equal(self_clean, self_changed)
                    meta = dict(window=int(window), target=columns[channel], command=columns[command],
                                channel=channel, kind=kind, sign=sign, duration=128, raw_delta=delta,
                                changed=bool(delta != 0), range_valid=bool(actual_raw.min() >= -1e-4 and actual_raw.max() <= 100+1e-4))
                    for mode, net in models.items():
                        absolute, correction = predict_context(net, tensor, 5, len(changed))
                        original_absolute, original_correction = predictions[mode]
                        meta_mode = dict(meta, cross_output_rms=float(np.sqrt(np.square(absolute.astype(float)-original_absolute).mean())),
                                         correction_output_rms=float(np.sqrt(np.square(correction.astype(float)-original_correction).mean())))
                        clean_error = errors_for(clean[5:, :15], self_clean, original_absolute, original_correction)
                        changed_error = errors_for(changed[5:, :15], self_changed, absolute, correction)
                        ref, lim = calibrations[mode]
                        semantic_rows.extend(case_rows(changed_error, clean_error, ref, lim, meta_mode,
                                                       channel, mode, localizable=kind == 'position_only'))
    pd.DataFrame(shift_rows).to_csv(OUT / 'target_shift_cases.csv', index=False)
    pd.DataFrame(semantic_rows).to_csv(OUT / 'valve_semantic_cases.csv', index=False)
    write_json(OUT / 'target_isolation_checks.json', invariance)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUT / 'status.json', dict(status='RUNNING', job_id=os.environ.get('SLURM_JOB_ID')))
    for name in ('run.py', 'model.py', 'PROTOCOL.md', 'run.sbatch'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'config.json', CONFIG)
    model = optimizer = batch = before_rng = None
    begin = time.perf_counter()
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available()
        device = torch.device('cuda')
        real, _ = load_arrays()
        arrays = {r: torch.from_numpy(np.array(real[r], order='C')).to(device) for r in (1, 2, 3)}
        columns = json.loads((DATA / 'columns.json').read_text())['all']
        with (DATA / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        self_model = SelfOnlyGDN().to(device)
        self_model.load_state_dict(torch.load(SELF / 'checkpoint.pt', map_location=device, weights_only=True))
        # Keep the historical requires_grad flags for bitwise replay. Changing
        # them altered inference arithmetic in the paired diagnostic. Freezing
        # here means inference_mode, no optimizer ownership, and an unchanged
        # state hash (including BN buffers), checked again at completion.
        self_model.eval()
        self_state_before = state_hash(self_model)
        checks = preflight(self_model, arrays[1], columns)
        self_errors, periods = {}, list(period_segments(real))
        (OUT / 'self').mkdir()
        for role, r, a, b in periods:
            start = max(a, 5)
            error = residuals(self_model, arrays[r], start, b)
            assert np.array_equal(error, np.load(SELF / f'self-only/{role}_residuals.npy'))
            self_errors[role] = error
            np.save(OUT / f'self/{role}_residuals.npy', error)
        checks['self_replays'] = dict(periods=len(periods), max_difference=0)
        write_json(OUT / 'preflight.json', checks)
        fit_end = SPLITS['fit'][1]
        fit = torch.cat([arrays[1][:fit_end], arrays[2][:fit_end]])
        eligible = torch.cat([torch.arange(5, fit_end), torch.arange(fit_end+5, 2*fit_end)])
        assert len(eligible) == 393206
        teacher = torch.zeros((len(fit), 15), device=device)
        for r in (1, 2):
            error = residuals(self_model, arrays[r], 5, fit_end)
            teacher[(r-1)*fit_end+5:r*fit_end] = torch.from_numpy(error).to(device)
        models, calibrations, normal_rows, manifests, graph_rows = {}, {}, [], [], []
        write_json(OUT / 'ranges.json', {role: dict(record=r, start=max(a, 5), end=b) for role, r, a, b in periods})
        for mode in MODES:
            folder = OUT / mode
            folder.mkdir()
            torch.manual_seed(CONFIG['seed'])
            model = ContextBranch(mode).to(device)
            initial_hash = state_hash(model)
            assert initial_hash == checks['paired_initial_hash']
            optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])
            best, best_epoch, updates, curve = float('inf'), None, 0, []
            mode_start = time.perf_counter()
            for epoch in range(CONFIG['epochs']):
                order = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(CONFIG['seed']+epoch))].to(device)
                model.train()
                sums = np.zeros(3)
                seen, maximum_gradient = 0, 0.
                for offset in range(0, len(order), CONFIG['batch']):
                    indices = order[offset:offset+CONFIG['batch']]
                    batch = context_history(fit, indices)
                    before_rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
                    optimizer.zero_grad(set_to_none=True)
                    absolute, correction = model(batch)
                    cross_loss = (absolute-fit[indices, :15]).square().mean()
                    corrected_loss = (correction-teacher[indices]).square().mean()
                    prior = model.prior_loss()
                    loss = .5*(cross_loss+corrected_loss) + CONFIG['prior_strength']*prior
                    assert torch.isfinite(loss) and torch.isfinite(absolute).all() and torch.isfinite(correction).all()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                    optimizer.step()
                    sums += np.array([float(cross_loss.detach()), float(corrected_loss.detach()), float(prior.detach())])*len(indices)
                    seen += len(indices)
                    maximum_gradient = max(maximum_gradient, float(norm))
                    updates += 1
                validation = []
                for r in (1, 2):
                    a, b = SPLITS['validation']
                    absolute, correction = predict_context(model, arrays[r], a, b)
                    errors = errors_for(np.asarray(real[r][a:b, :15]), self_errors[f'validation{r}'], absolute, correction)
                    validation.append([float(np.square(errors[k].astype(float)).mean()) for k in ('cross', 'corrected')])
                value = float(np.mean(validation))
                row = dict(model=mode, epoch=epoch+1, updates=updates,
                           train_cross_mse=sums[0]/seen, train_corrected_mse=sums[1]/seen,
                           train_prior_loss=sums[2]/seen, validation_cross_mse=float(np.mean(validation, axis=0)[0]),
                           validation_corrected_mse=float(np.mean(validation, axis=0)[1]),
                           validation_objective=value, maximum_gradient=maximum_gradient)
                curve.append(row)
                if value < best:
                    best, best_epoch = value, epoch+1
                    torch.save(model.state_dict(), folder / 'checkpoint.pt')
                write_json(folder / 'training.json', curve)
                print(row, flush=True)
            model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location=device, weights_only=True))
            all_errors = {}
            for role, r, a, b in periods:
                start = max(a, 5)
                absolute, correction = predict_context(model, arrays[r], start, b)
                all_errors[role] = errors_for(np.asarray(real[r][start:b, :15]), self_errors[role], absolute, correction)
            reference, limits, rows = summarize_normal(all_errors, folder, mode)
            normal_rows.extend(rows)
            calibrations[mode] = (reference, limits)
            # Reinstantiate and reload rather than merely comparing an array to itself.
            replay = ContextBranch(mode).to(device)
            replay.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location=device, weights_only=True))
            replay_checks = []
            for r in (1, 2):
                a, b = SPLITS['validation']
                absolute, correction = predict_context(replay, arrays[r], a, b)
                errors = errors_for(np.asarray(real[r][a:b, :15]), self_errors[f'validation{r}'], absolute, correction)
                for form in ('cross', 'corrected'):
                    assert np.array_equal(errors[form], np.load(folder / f'validation{r}_{form}_residuals.npy'))
                    replay_checks.append(dict(record=r, head=form, max_difference=0))
            write_json(folder / 'replay.json', replay_checks)
            del replay
            weights, allowed = model.graph()
            alpha = weights.detach().cpu().numpy()
            for i in range(15):
                for j in range(14):
                    graph_rows.append(dict(model=mode, target=columns[i], source=columns[j+15],
                                           active=bool(allowed[i, j]), weight=float(alpha[i, j]),
                                           entropy=float(-np.sum(alpha[i]*np.log(alpha[i]+1e-30))),
                                           documented=bool(i in TARGET_ROWS and j == COMMAND_COLS[TARGET_ROWS.index(i)])))
            models[mode] = model
            manifests.append(dict(model=mode, parameters=CONFIG['branch_parameters'], frozen_self_parameters=4161,
                                  initial_hash=initial_hash, checkpoint_sha256=sha(folder / 'checkpoint.pt'),
                                  updates=updates, best_epoch=best_epoch, best_validation_objective=best,
                                  fit_and_normal_evaluation_seconds=time.perf_counter()-mode_start))
            write_json(OUT / 'models.json', manifests)
            pd.DataFrame(normal_rows).to_csv(OUT / 'normal_scores.csv', index=False)
        pd.DataFrame(graph_rows).to_csv(OUT / 'graph_weights.csv', index=False)
        interventions(models, calibrations, self_model, real, scaler, columns, device)
        assert state_hash(self_model) == self_state_before
        assert all(p.grad is None for p in self_model.parameters())
        assert not self_model.training and not self_model.bn_graph.training and not self_model.bn_output.training
        write_json(OUT / 'manifest.json', dict(normal_only=True, train4_used=False,
            self_state_unchanged=True, self_state_sha256=self_state_before,
            self_checkpoint_sha256=sha(SELF / 'checkpoint.pt'), data_manifest_sha256=sha(DATA / 'manifest.json'),
            source_sha256={name: sha(HERE / name) for name in ('run.py', 'model.py', 'PROTOCOL.md', 'run.sbatch')},
            dependency_sha256={name: sha(ROOT / 'experiments/relations' / name) for name in
                               ('common.py', 'train_gdn.py', 'gdn_model.py', 'diagnose_gdn.py')},
            seconds=time.perf_counter()-begin, gpu=torch.cuda.get_device_name(0),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
        write_json(OUT / 'status.json', dict(status='COMPLETED', job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        write_json(OUT / 'status.json', dict(status='FAILED', job_id=os.environ.get('SLURM_JOB_ID'), traceback=traceback.format_exc()))
        if model is not None:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                            batch=batch, pre_forward_rng=before_rng), OUT / 'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
