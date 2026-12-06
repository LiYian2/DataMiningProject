"""One-seed 2x2 CATCH context/frequency study; prepare, preflight, or one cell.

All fitting and evaluation here use normal train1/2/3 only. Attack evaluation is
frozen in FACTORIAL_PROTOCOL.md but belongs to a later, separate script.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/relations'))
from common import DATA, SPLITS, WIDTH, paired_normal, period_segments, sha, write_json
from train_catch import backbone_config, energies
from trained_mask import initial_model, infer, seed, target_loss
from strict_mask_screen import strict_attention

SEED = 2021
EXTRA = ['DM-PWIT-03', 'DM-HT01-D', 'DM-TWIT-04']
CELLS = ('frequency-real', 'frequency-copy', 'shared-real', 'shared-copy')
FORMS = ('time', 'frequency', 'joint')
CACHE = ROOT / 'results/evidence_paths/factorial-normal-data-v1'
PREFLIGHT = ROOT / 'results/evidence_paths/factorial-preflight-v1'
FREEZE = HERE / 'FACTORIAL_FREEZE.json'


def check_prospective_freeze():
    """The launcher records these hashes before queuing any stage."""
    expected = json.loads(FREEZE.read_text())
    assert {'context_factorial.py', 'FACTORIAL_PROTOCOL.md'} <= set(expected)
    for filename, digest in expected.items():
        assert sha(HERE / filename) == digest, f'Changed prospective source: {filename}'
    return expected


def snapshot_sources(out):
    paths = {HERE / 'context_factorial.py', HERE / 'FACTORIAL_PROTOCOL.md', FREEZE}
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve()
        project_source = path.is_relative_to(ROOT / 'experiments') or path.is_relative_to(ROOT / 'CATCH')
        if path.suffix == '.py' and project_source:
            paths.add(path)
    paths.update((ROOT / 'CATCH/ts_benchmark/baselines/catch').rglob('*.py'))
    inventory = {}
    for path in sorted(paths):
        relative = path.relative_to(ROOT)
        destination = out / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        inventory[str(relative)] = sha(path)
        assert sha(destination) == inventory[str(relative)]
    write_json(out / 'source_inventory.json', inventory)
    return inventory


def verify_source_inventory(inventory):
    for relative, digest in inventory.items():
        assert sha(ROOT / relative) == digest, f'Changed source: {relative}'


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(memoryview(value.detach().cpu().numpy()).cast('B'))
    return digest.hexdigest()


def prepare(out, source_inventory):
    """Fit only the three new channels; preserve the old29 scaled values exactly."""
    assert json.loads((DATA / 'status.json').read_text())['status'] == 'COMPLETED'
    old_manifest = json.loads((DATA / 'manifest.json').read_text())
    old_columns = json.loads((DATA / 'columns.json').read_text())
    base_names, target_names = old_columns['base'], old_columns['targets']
    assert len(base_names) == 29 and len(target_names) == 15
    assert base_names[:15] == target_names
    extras, old_values, alignment, input_hashes = {}, {}, [], {}
    for path in (DATA / 'manifest.json', DATA / 'columns.json', DATA / 'scaler.pkl'):
        input_hashes[str(path.relative_to(ROOT))] = sha(path)
    # Freeze normal source files before parsing or fitting their values.
    for record in (1, 2, 3):
        path = DATA / f'train{record}_real.npy'
        input_hashes[str(path.relative_to(ROOT))] = sha(path)
        for view, prefix in (('hai', 'hai'), ('haiend', 'end')):
            path = ROOT / f'dataset/{view}-23.05/{prefix}-train{record}.csv'
            relative = str(path.relative_to(ROOT))
            digest = sha(path)
            assert digest == old_manifest['source_sha256'][relative]
            input_hashes[relative] = digest
    write_json(out / 'input_freeze.json', {
        'source_sha256': input_hashes, 'new_scaler_fit': {'records': [1, 2], 'start': 0, 'end': 196608},
        'extra_columns': EXTRA, 'base_scaler_changed': False, 'train4_used': False,
    })
    for record in (1, 2, 3):
        hai, end = paired_normal(record)
        assert hai.index.equals(end.index) and hai.index.is_unique
        assert hai.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
        old_values[record] = np.load(DATA / f'train{record}_real.npy', mmap_mode='r')
        assert old_values[record].shape == (len(hai), 50)
        extras[record] = end[EXTRA].to_numpy(dtype=np.float64)
        assert np.isfinite(extras[record]).all()
        alignment.append({'record': record, 'rows': len(hai), 'start': str(hai.index[0]),
                          'end': str(hai.index[-1]), 'exact_timestamp_pairing': True})
        del hai, end
    assert alignment[0]['end'] < alignment[1]['start'] < alignment[1]['end'] < alignment[2]['start']
    fit_end = SPLITS['fit'][1]
    assert SPLITS['fit'] == (0, 196608)
    fit = np.concatenate([extras[record][:fit_end] for record in (1, 2)])
    scaler = StandardScaler().fit(fit)
    assert scaler.n_samples_seen_ == 393216
    assert np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all()
    with (out / 'extra_scaler.pkl').open('xb') as stream:
        pickle.dump(scaler, stream)
    np.savez(out / 'extra_scaler.npz', mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_,
             samples=np.array(scaler.n_samples_seen_))
    pd.DataFrame({'channel': EXTRA, 'mean': scaler.mean_, 'scale': scaler.scale_,
                  'fit_unique_values': [len(np.unique(fit[:, j])) for j in range(3)]}).to_csv(
        out / 'extra_fit_statistics.csv', index=False)
    cache_hashes = {}
    for record in (1, 2, 3):
        values = np.zeros((len(old_values[record]), 50), dtype=np.float32)
        values[:, :29] = old_values[record][:, :29]
        values[:, 29:32] = scaler.transform(extras[record]).astype(np.float32)
        assert np.array_equal(values[:, :29], old_values[record][:, :29])
        assert np.isfinite(values).all() and np.all(values[:, 32:] == 0)
        path = out / f'train{record}_real.npy'
        np.save(path, values)
        cache_hashes[path.name] = sha(path)
        del values
    columns = {'base': base_names, 'targets': target_names, 'extra': EXTRA,
               'all': base_names + EXTRA + [f'zero_padding_{j:02d}' for j in range(18)],
               'copy_target_indices': [0, 1, 2], 'extra_slots': [29, 30, 31], 'zero_slots': list(range(32, 50))}
    write_json(out / 'columns.json', columns)
    for filename in ('columns.json', 'extra_scaler.pkl', 'extra_scaler.npz'):
        cache_hashes[filename] = sha(out / filename)
    verify_source_inventory(source_inventory)
    write_json(out / 'manifest.json', {
        'normal_only': True, 'train4_used': False, 'attack_data_used': False,
        'records': alignment, 'splits': SPLITS, 'fit_points': 393216,
        'base_scaler_sha256': sha(DATA / 'scaler.pkl'), 'base29_exactly_preserved': True,
        'old_data_manifest_sha256': sha(DATA / 'manifest.json'),
        'input_sha256': input_hashes, 'cache_sha256': cache_hashes,
        'source_sha256': source_inventory, 'extra_columns': EXTRA,
        'copy_definition': 'Copy the already scaled target columns0:3 into29:32; eighteen remaining slots stay zero.',
    })


def load_cache():
    assert json.loads((CACHE / 'status.json').read_text())['status'] == 'COMPLETED'
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    assert manifest['train4_used'] is False and manifest['attack_data_used'] is False
    assert manifest['extra_columns'] == EXTRA and manifest['base29_exactly_preserved'] is True
    assert manifest['base_scaler_sha256'] == sha(DATA / 'scaler.pkl')
    assert manifest['old_data_manifest_sha256'] == sha(DATA / 'manifest.json')
    verify_source_inventory(manifest['source_sha256'])
    for filename, digest in manifest['cache_sha256'].items():
        assert sha(CACHE / filename) == digest
    data = {record: np.load(CACHE / f'train{record}_real.npy', mmap_mode='r') for record in (1, 2, 3)}
    return data, manifest


def cell_inputs(data, context, record, indices):
    values = np.array(data[record][indices], dtype=np.float32, order='C', copy=True)
    if context == 'copy':
        values[..., 29:32] = values[..., :3]
    elif context != 'real':
        raise ValueError(context)
    assert values.shape[-1] == 50 and np.isfinite(values).all()
    assert np.all(values[..., 32:] == 0)
    return values


def shift_target(values, context, target, sign, start, end):
    changed = values.copy()
    changed[start:end, target] += sign * 3
    if context == 'copy':
        # These are calculated copies of the measured target, not independent readouts.
        changed[:, 29:32] = changed[:, :3]
    assert np.all(changed[:, 32:] == 0)
    return changed


def build(mask):
    model, digest = initial_model(backbone_config(), mask)
    handles = strict_attention(model)
    assert sum(parameter.numel() for parameter in model.parameters()) == 386726720
    return model, handles, digest


def preflight(out, data):
    rows, expected_digest, expected_rng = [], None, None
    indices = np.arange(2 * WIDTH).reshape(2, WIDTH)
    for cell in CELLS:
        mask, context = cell.split('-')
        values = cell_inputs(data, context, 1, indices)
        assert np.array_equal(values[..., :29], data[1][indices][..., :29])
        if context == 'copy':
            assert np.array_equal(values[..., 29:32], values[..., :3])
            for target in range(15):
                changed = shift_target(values[0], context, target, 1, 960, 1088)
                assert np.array_equal(changed[:, 29:32], changed[:, :3])
                assert np.array_equal(changed[:, 3:29][:, np.arange(3, 29) != target],
                                      values[0, :, 3:29][:, np.arange(3, 29) != target])
        model, handles, digest = build(mask)
        expected_digest = expected_digest or digest
        assert digest == expected_digest
        blocked = []
        for attention, _ in model.frequency_transformer.transformer.layers:
            handles.append(attention.fn.register_forward_hook(
                lambda module, args, result: blocked.append(float(
                    (result[1] * (model.mask_generator.last_mask[:, None] == 0)).sum(-1).max().detach()))))
        tensor = torch.from_numpy(values).cuda()
        model.train(); model.zero_grad(set_to_none=True); seed(SEED)
        output, frequency, dc = model(tensor)
        assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
        altered_output = output.detach().clone(); altered_output[:, :, 15:] += 100
        assert torch.equal(target_loss(output.detach(), tensor), target_loss(altered_output, tensor))
        sampled = model.mask_generator.last_mask.reshape(2, model.mask_generator.patch_count, 50, 50)
        assert torch.all(sampled.diagonal(dim1=-2, dim2=-1) == 1)
        if mask == 'shared':
            assert torch.equal(sampled, sampled[:, :1].expand_as(sampled))
        after_rng = torch.cuda.get_rng_state()
        if expected_rng is None:
            expected_rng = after_rng
        else:
            assert torch.equal(after_rng, expected_rng), 'All cells must consume matching forward RNG.'
        loss = target_loss(output, tensor) + .005 * dc
        assert torch.isfinite(loss)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        assert blocked and max(blocked) == 0
        rows.append({'cell': cell, 'parameters': sum(p.numel() for p in model.parameters()),
                     'parameters_with_gradient': sum(p.numel() for p in model.parameters() if p.grad is not None),
                     'initial_state_sha256': digest, 'loss': float(loss.detach()),
                     'gradient_norm': float(norm), 'blocked_attention_mass_max': max(blocked),
                     'matching_rng': True, 'copy_slots_exactly_three': True})
        write_json(out / 'checks.json', rows)
        for handle in handles:
            handle.remove()
        del model, tensor, output, frequency, dc, loss, norm, altered_output, sampled
        gc.collect(); torch.cuda.empty_cache()
    original = ROOT / 'results/relations/catch-context-2021/existing/manifest.json'
    assert expected_digest == json.loads(original.read_text())['initial_state_sha256']
    assert len({row['parameters_with_gradient'] for row in rows}) == 1
    write_json(out / 'manifest.json', {'cells': CELLS, 'initial_state_sha256': expected_digest,
        'cache_manifest_sha256': sha(CACHE / 'manifest.json'), 'gpu': torch.cuda.get_device_name(0),
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(), 'no_optimizer_updates': True})


def normal_residuals(model, data, context, record, start, end):
    assert (end - start) % WIDTH == 0
    blocks = []
    for absolute_start in range(start, end, WIDTH):
        values = cell_inputs(data, context, record, slice(absolute_start, absolute_start + WIDTH))
        error, _, _ = infer(model, values, SEED + record * 100000 + absolute_start // WIDTH)
        blocks.append(error)
    return np.ascontiguousarray(np.stack(blocks), dtype=np.float32)


def evaluate_normal(model, data, context, cell, out):
    errors, scores = {}, {}
    for role, record, start, end in period_segments(data):
        residual = normal_residuals(model, data, context, record, start, end)
        errors[role] = residual
        np.save(out / f'{role}_residuals.npy', residual)
        scores[role] = {form: value.mean(1) for form, value in energies(residual).items()}
    limits = {form: float(np.quantile(np.r_[scores['calibration1'][form], scores['calibration2'][form]], .99))
              for form in FORMS}
    write_json(out / 'thresholds.json', limits)
    rows, channels = [], []
    targets = json.loads((CACHE / 'columns.json').read_text())['targets']
    for role, forms in scores.items():
        for form, score in forms.items():
            alarm = score > limits[form]
            episodes = int(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum())
            rows.append({'cell': cell, 'period': role, 'scoring': form, 'points': len(score),
                         'threshold': limits[form], 'normal_fpr': float(alarm.mean()),
                         'mean_score': float(score.mean()), 'alarm_episodes_per_hour': episodes / (len(score) / 3600)})
            np.save(out / f'{role}_{form}_scores.npy', score)
        values = errors[role].astype(np.float64).reshape(-1, 15)
        for j, target in enumerate(targets):
            channels.append({'period': role, 'target': target, 'mse': float(np.square(values[:, j]).mean()),
                             'bias': float(values[:, j].mean()), 'residual_variance': float(values[:, j].var())})
    pd.DataFrame(rows).to_csv(out / 'normal_scores.csv', index=False)
    pd.DataFrame(channels).to_csv(out / 'channel_mse.csv', index=False)
    # Reloaded checkpoint and actual same-hardware replay; never change tolerance.
    model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
    replay = normal_residuals(model, data, context, 1, *SPLITS['validation'])
    exact = bool(np.array_equal(replay, errors['validation1']))
    write_json(out / 'replay.json', {'validation1_exact': exact,
        'maximum_absolute_difference': float(np.max(np.abs(replay.astype(np.float64) - errors['validation1'])))})
    if not exact:
        np.save(out / 'failed_validation1_replay.npy', replay)
        raise AssertionError('Exact validation replay failed; preserve the failure without relaxing tolerance.')
    cases = []
    selected = np.linspace(0, len(errors['train3']) - 1, 8, dtype=int)
    lo, hi = (WIDTH - 128) // 2, (WIDTH - 128) // 2 + 128
    with (DATA / 'scaler.pkl').open('rb') as stream:
        old_scaler = pickle.load(stream)
    for window in selected:
        start = int(window * WIDTH)
        clean = cell_inputs(data, context, 3, slice(start, start + WIDTH))
        baseline = errors['train3'][window].astype(np.float64)
        clean_alarm = np.square(baseline[lo:hi]).mean(1) > limits['time']
        for j, target in enumerate(targets):
            for sign in (-1, 1):
                changed = shift_target(clean, context, j, sign, lo, hi)
                shifted, _, _ = infer(model, changed, SEED + 300000 + int(window))
                energy = np.square(shifted[lo:hi])
                alarm = energy.mean(1) > limits['time']
                rank = np.argsort(-energy.mean(0), kind='stable')
                raw = changed[lo:hi, j] * old_scaler.scale_[j] + old_scaler.mean_[j]
                cases.append({'cell': cell, 'window': int(window), 'target': target, 'sign': sign,
                    'coverage': float(alarm.mean()), 'preexisting_alarm_coverage': float(clean_alarm.mean()),
                    'new_alarm_coverage': float((alarm & ~clean_alarm).mean()), 'hit': bool(alarm.any()),
                    'target_hit1': bool(rank[0] == j), 'target_hit3': bool(j in rank[:3]),
                    'joint_hit1': bool(alarm.any() and rank[0] == j),
                    'joint_hit3': bool(alarm.any() and j in rank[:3]),
                    'out_of_valve_bounds_fraction': float(((raw < 0) | (raw > 100)).mean())
                        if target.endswith('Z') and 'CV' in target else None})
    table = pd.DataFrame(cases)
    assert len(table) == 240
    table.to_csv(out / 'partial_shift_cases.csv', index=False)
    table.groupby('cell').agg(cases=('hit', 'size'), coverage=('coverage', 'mean'),
        new_coverage=('new_alarm_coverage', 'mean'), hit1=('target_hit1', 'mean'),
        joint1=('joint_hit1', 'mean')).to_csv(out / 'partial_shift_summary.csv')


def train_cell(out, cell, data, source_inventory):
    assert json.loads((PREFLIGHT / 'status.json').read_text())['status'] == 'COMPLETED'
    preflight_manifest = json.loads((PREFLIGHT / 'manifest.json').read_text())
    assert preflight_manifest['cache_manifest_sha256'] == sha(CACHE / 'manifest.json')
    verify_source_inventory(json.loads((PREFLIGHT / 'source_inventory.json').read_text()))
    mask, context = cell.split('-')
    config = backbone_config()
    assert config.num_epochs == 12 and config.batch_size == 32 and config.dc_lambda == .005
    write_json(out / 'backbone_config.json', vars(config))
    write_json(out / 'cell_config.json', {'cell': cell, 'mask': mask, 'context': context, 'seed': SEED,
        'extra_columns': EXTRA, 'copy_target_indices': [0, 1, 2], 'fit': SPLITS['fit'],
        'cache_manifest_sha256': sha(CACHE / 'manifest.json'), 'prospective_freeze_sha256': sha(FREEZE),
        'evaluation_rng_base': SEED, 'train4_used': False, 'attack_data_used': False})
    starts = np.arange(0, SPLITS['fit'][1] - WIDTH + 1, 128)
    pairs = np.concatenate([np.c_[np.full(len(starts), record), starts] for record in (1, 2)])
    np.save(out / 'training_windows.npy', pairs)
    for epoch in range(12):
        np.save(out / f'epoch{epoch + 1}_order.npy', np.random.default_rng(SEED + epoch).permutation(len(pairs)))
    model = optimizer = batch = before_rng = None
    begin = time.perf_counter(); cpu_begin = time.process_time()
    try:
        model, handles, initial_digest = build(mask)
        assert initial_digest == preflight_manifest['initial_state_sha256']
        main_parameters = [parameter for name, parameter in model.named_parameters() if 'mask_generator' not in name]
        optimizer = torch.optim.Adam([{'params': main_parameters, 'lr': 1e-4},
                                      {'params': model.mask_generator.parameters(), 'lr': 1e-5}])
        best, best_epoch, updates = float('inf'), None, 0
        history, step_seconds = [], []
        for epoch in range(12):
            order = np.load(out / f'epoch{epoch + 1}_order.npy')
            losses = []; epoch_begin = time.perf_counter()
            for step, offset in enumerate(range(0, len(order), 32)):
                tick = time.perf_counter(); model.train()
                block = [cell_inputs(data, context, int(record), slice(int(start), int(start) + WIDTH))
                         for record, start in pairs[order[offset:offset + 32]]]
                batch = torch.from_numpy(np.stack(block)).cuda()
                seed(SEED + epoch * 100000 + step)
                before_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
                optimizer.zero_grad(set_to_none=True)
                output, frequency, dc = model(batch)
                assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                reconstruction = target_loss(output, batch)
                loss = reconstruction + config.dc_lambda * dc
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step(); updates += 1
                losses.append([float(loss.detach()), float(reconstruction.detach()), float(dc.detach()), float(norm)])
                step_seconds.append(time.perf_counter() - tick)
                del output, frequency, dc, reconstruction, loss, norm
                if updates == 20:
                    profile = {'cell': cell, 'updates': updates,
                        'median_step_seconds': float(np.median(step_seconds[3:])),
                        'projected_training_seconds': float(np.median(step_seconds[3:]) * 1152),
                        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
                        'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(),
                        'cpu_seconds': time.process_time() - cpu_begin, 'wall_seconds': time.perf_counter() - begin,
                        'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
                    write_json(out / 'profile.json', profile); print('PROFILE', profile, flush=True)
            validation_by_record = [float(np.square(normal_residuals(model, data, context, record,
                *SPLITS['validation']).astype(np.float64)).mean()) for record in (1, 2)]
            validation = float(np.mean(validation_by_record)); assert np.isfinite(validation)
            history.append({'epoch': epoch + 1, 'updates': updates,
                'training_loss': float(np.mean(losses, axis=0)[0]),
                'target_loss': float(np.mean(losses, axis=0)[1]),
                'contrastive_loss': float(np.mean(losses, axis=0)[2]),
                'maximum_gradient_norm': float(np.max(losses, axis=0)[3]),
                'validation1_mse': validation_by_record[0], 'validation2_mse': validation_by_record[1],
                'validation_mse': validation, 'epoch_seconds': time.perf_counter() - epoch_begin})
            if validation < best:
                best = validation; best_epoch = epoch + 1
                torch.save(model.state_dict(), out / 'checkpoint.pt')
            write_json(out / 'training.json', history); print(cell, history[-1], flush=True)
        assert updates == 1152
        fit_seconds = time.perf_counter() - begin
        del optimizer; optimizer = None; model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
        before_evaluation = state_digest(model)
        evaluate_normal(model, data, context, cell, out)
        after_evaluation = state_digest(model)
        assert before_evaluation == after_evaluation
        assert all(parameter.grad is None for parameter in model.parameters())
        verify_source_inventory(source_inventory)
        write_json(out / 'manifest.json', {'cell': cell, 'mask': mask, 'context': context, 'seed': SEED,
            'initial_state_sha256': initial_digest, 'checkpoint_sha256': sha(out / 'checkpoint.pt'),
            'model_state_before_evaluation': before_evaluation, 'model_state_after_evaluation': after_evaluation,
            'parameters': sum(parameter.numel() for parameter in model.parameters()), 'updates': updates,
            'fit_windows_per_epoch': len(pairs), 'best_epoch': best_epoch, 'best_validation_mse': best,
            'fit_seconds': fit_seconds, 'elapsed_seconds': time.perf_counter() - begin,
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(),
            'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__, 'python_version': sys.version,
            'source_sha256': source_inventory, 'cache_manifest_sha256': sha(CACHE / 'manifest.json'),
            'base_scaler_sha256': sha(DATA / 'scaler.pkl'), 'extra_scaler_sha256': sha(CACHE / 'extra_scaler.pkl'),
            'normal_only': True, 'train4_used': False, 'attack_data_used': False,
            'evaluation_rng_base': SEED, 'synthetic_input_cases': 240,
            'uncertainty_scope': 'One matched training seed; no cross-seed interaction claim.'})
        for handle in handles:
            handle.remove()
    except Exception:
        if model is not None:
            torch.save({'model': model.state_dict(),
                'optimizer': optimizer.state_dict() if optimizer is not None else None,
                'batch': batch, 'pre_forward_rng': before_rng}, out / 'failure_state.pt')
        raise


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--cell', choices=CELLS)
    args = parser.parse_args()
    out = CACHE if args.prepare else PREFLIGHT if args.preflight else ROOT / f'results/evidence_paths/factorial-{args.cell}-2021-v1'
    out.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    write_json(out / 'status.json', {'status': 'RUNNING', 'host': os.uname().nodename,
                                   'action': 'prepare' if args.prepare else 'preflight' if args.preflight else args.cell})
    try:
        check_prospective_freeze()
        inventory = snapshot_sources(out)
        if args.prepare:
            prepare(out, inventory)
        else:
            torch.set_num_threads(4)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
            torch.cuda.reset_peak_memory_stats()
            data, _ = load_cache()
            if args.preflight:
                preflight(out, data)
            else:
                train_cell(out, args.cell, data, inventory)
        verify_source_inventory(inventory)
        write_json(out / 'status.json', {'status': 'COMPLETED', 'elapsed_seconds': time.perf_counter() - begin})
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
