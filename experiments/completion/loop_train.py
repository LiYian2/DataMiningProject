"""Bounded CATCH soft-loop experiment; only normal data and fixed digital probes."""
import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import torch

import mask_closure as mc
from loop_prior import (LoopPrior, make_design, gradient_probe_starts, GRADIENT_SEEDS,
                        mask_gradient_norm, calibrate_strength, density_matching_step)

cf = mc.cf
HERE, ROOT = mc.HERE, mc.ROOT
BASE = ROOT / 'results/completion/loop-v1'
PREFLIGHT = BASE / 'preflight'
ANCHOR = mc.ANCHORS['frequency-zero']
CELLS = ('physical', 'shuffled', 'physical-weak', 'generic1', 'generic2', 'generic3')


def check_freeze(path):
    frozen = json.loads(path.read_text())
    for relative, digest in frozen['source'].items():
        assert cf.sha(ROOT / relative) == digest, relative
    for relative, digest in frozen.get('evidence', {}).items():
        assert cf.sha(ROOT / relative) == digest, relative
    return frozen


def snapshot(out, freeze):
    cf.FREEZE = freeze
    inventory = cf.snapshot_sources(out)
    names = ['LOOP_DESIGN.md', 'LOOP_PREFLIGHT.md', freeze.name]
    if freeze.name == 'LOOP_FREEZE.json':
        names.append('LOOP_PROTOCOL.md')
    for name in names:
        path = HERE / name
        relative = str(path.relative_to(ROOT))
        target = out / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        inventory[relative] = cf.sha(path)
    cf.write_json(out / 'source_inventory.json', inventory)
    return inventory


def design(out):
    columns = json.loads((cf.CACHE / 'columns.json').read_text())['base']
    matrices, manifest = make_design(columns)
    np.savez(out / 'prior_matrices.npz', **matrices)
    cf.write_json(out / 'prior_design.json', manifest)
    return matrices


def preflight(out, data, matrices):
    model = prior = batch = rng = None
    phase = 'build'
    try:
        model, handles, digest = cf.build('frequency')
        assert digest == json.loads((ANCHOR / 'manifest.json').read_text())['initial_state_sha256']
        initial = cf.state_digest(model)
        batch = torch.from_numpy(mc.cell_inputs(data, 'zero', 1, np.arange(4096).reshape(2, 2048))).cuda()
        phase = 'observer_equivalence'
        model.train(); cf.seed(2021)
        rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
        with torch.no_grad():
            ordinary = tuple(x.detach().clone() for x in model(batch))
            ordinary_rng = torch.cuda.get_rng_state().clone()
            ordinary_cpu_rng = torch.get_rng_state().clone()
            prior = LoopPrior(model, matrices, 'physical')
            cf.seed(2021)
            observed = model(batch)
            assert all(torch.equal(a, b) for a, b in zip(ordinary, observed))
            assert torch.equal(ordinary_rng, torch.cuda.get_rng_state())
            assert torch.equal(ordinary_cpu_rng, torch.get_rng_state())
        del ordinary, observed
        mass = []
        for attention, _ in model.frequency_transformer.transformer.layers:
            handles.append(attention.fn.register_forward_hook(lambda module, args, output:
                mass.append(float((output[1] * (model.mask_generator.last_mask[:, None] == 0))
                                  .sum(-1).max().detach()))))
        starts = gradient_probe_starts()
        np.save(out / 'gradient_probe_starts.npy', starts)
        rows = []
        for record in (1, 2):
            phase = f'gradient_record{record}'
            values = [mc.cell_inputs(data, 'zero', record, slice(int(a), int(a) + 2048)) for a in starts]
            batch = torch.from_numpy(np.stack(values)).cuda()
            model.train(); model.zero_grad(set_to_none=True); cf.seed(GRADIENT_SEEDS[record])
            rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
            output, frequency, dc = model(batch)
            assert all(torch.isfinite(x).all() for x in (output, frequency, dc))
            base = cf.target_loss(output, batch) + .005 * dc
            penalty = prior.penalty()
            base_norm = mask_gradient_norm(base, model)
            prior_norm = mask_gradient_norm(penalty, model, retain_graph=False)
            rows.append(dict(record=record, rng=GRADIENT_SEEDS[record], base_loss=float(base.detach()),
                prior_loss=float(penalty.detach()), base_gradient_norm=base_norm,
                prior_gradient_norm=prior_norm, density=prior.density()))
            assert max(mass) == 0 and all(p.grad is None for p in model.parameters())
            prior.logits = None
            del output, frequency, dc, base, penalty
        assert initial == cf.state_digest(model)
        strength = calibrate_strength([r['base_gradient_norm'] for r in rows],
                                      [r['prior_gradient_norm'] for r in rows])
        cf.write_json(out / 'gradient_checks.json', rows)
        cf.write_json(out / 'strength.json', strength)
        phase = 'anchor_replay'
        batch = None
        rng = dict(record=1, interval=list(cf.SPLITS['validation']),
                   formula='2021 + 100000 + absolute_start//2048')
        # Hash the large checkpoint only in the allocated compute container.
        anchor_manifest = json.loads((ANCHOR / 'manifest.json').read_text())
        assert cf.sha(ANCHOR / 'checkpoint.pt') == anchor_manifest['checkpoint_sha256']
        model.load_state_dict(torch.load(ANCHOR / 'checkpoint.pt', map_location='cpu', weights_only=True))
        before = cf.state_digest(model)
        actual = cf.normal_residuals(model, data, 'zero', 1, *cf.SPLITS['validation'])
        expected = np.load(ANCHOR / 'validation1_residuals.npy')
        exact = bool(np.array_equal(actual, expected))
        if not exact:
            np.save(out / 'failed_anchor_actual.npy', actual)
            np.save(out / 'failed_anchor_expected.npy', expected)
            np.save(out / 'failed_anchor_inputs.npy', mc.cell_inputs(data, 'zero', 1,
                    slice(*cf.SPLITS['validation'])))
        assert exact and before == cf.state_digest(model)
        cf.write_json(out / 'manifest.json', dict(initial_state_sha256=digest, no_optimizer_updates=True,
            observer_outputs_exact=True, observer_rng_exact=True, blocked_attention_mass_max=max(mass),
            anchor_replay_exact=exact, cache_manifest_sha256=cf.sha(cf.CACHE / 'manifest.json'),
            anchor_manifest_sha256=cf.sha(ANCHOR / 'manifest.json'),
            anchor_checkpoint_sha256=anchor_manifest['checkpoint_sha256']))
        for handle in handles:
            handle.remove()
        prior.remove()
    except Exception:
        if model is not None:
            torch.save(dict(phase=phase, model=model.state_dict(), batch=batch, pre_forward_rng=rng),
                       out / 'failure_state.pt')
        raise


def selected_density(model, prior, data, out):
    """Same seed/windows as normal scoring; retain all periods, match only val1/2."""
    rows = []
    for role, record, a, b in cf.period_segments(data):
        for start in range(a, b, 2048):
            cf.infer(model, mc.cell_inputs(data, 'zero', record, slice(start, start + 2048)),
                     2021 + record * 100000 + start // 2048)
            rows.append(dict(period=role, record=record, start=start, **prior.density()))
    cf.write_json(out / 'edge_density_windows.json', rows)
    validation = [r for r in rows if r['period'] in ('validation1', 'validation2')]
    weights = np.array([r['known_edge_observations'] for r in validation])
    value = float(np.average([r['known_expected'] for r in validation], weights=weights))
    summary = dict(validation_known_expected=value, validation_windows=len(validation),
                   denominator='known19 directed off-diagonal342; weighted by observed edges')
    cf.write_json(out / 'edge_density.json', summary)
    return summary


def long_probes(model, data, cell, out):
    """480 actual forwards: 8 fixed backgrounds × 15 targets × 2 signs × 2 lengths."""
    targets = json.loads((cf.CACHE / 'columns.json').read_text())['targets']
    limits = json.loads((out / 'thresholds.json').read_text())
    baseline = np.load(out / 'train3_residuals.npy')
    windows = np.linspace(0, len(baseline) - 1, 8, dtype=int)
    residuals = np.lib.format.open_memmap(out / 'probe_residuals.npy', mode='w+',
                                         dtype=np.float32, shape=(480, 2048, 15))
    with (cf.DATA / 'scaler.pkl').open('rb') as stream:
        scaler = pickle.load(stream)
    rows, count = [], 0
    for window in windows:
        clean = mc.cell_inputs(data, 'zero', 3, slice(int(window * 2048), int((window + 1) * 2048)))
        clean_energy = cf.energies(baseline[window:window + 1])
        for length in (128, 512):
            lo, hi = (2048 - length) // 2, (2048 + length) // 2
            for j, target in enumerate(targets):
                for sign in (-1, 1):
                    changed = clean.copy(); changed[lo:hi, j] += sign * 3
                    try:
                        error, _, _ = cf.infer(model, changed, 302021 + int(window))
                    except Exception:
                        np.savez(out / 'failed_probe.npz', input=changed, baseline=baseline[window],
                            case=count, window=window, target=j, sign=sign, length=length,
                            rng=302021 + int(window))
                        raise
                    residuals[count] = error
                    raw = changed[lo:hi, j] * scaler.scale_[j] + scaler.mean_[j]
                    outside = float(((raw < 0) | (raw > 100)).mean()) if target.endswith('Z') and 'CV' in target else None
                    for form, energy in cf.energies(error.astype(np.float32)[None]).items():
                        alarm = energy.mean(1) > limits[form]
                        clean_alarm = clean_energy[form].mean(1) > limits[form]
                        new = alarm & ~clean_alarm
                        rank = np.argsort(-energy[lo:hi].mean(0), kind='stable')
                        rows.append(dict(cell=cell, case=count, window=int(window), target=target, sign=sign,
                            length=length, scoring=form, coverage=float(alarm[lo:hi].mean()),
                            new_alarm_coverage=float(new[lo:hi].mean()),
                            interior_new_coverage=float(new[lo + 32:hi - 32].mean()),
                            post128_new_coverage=float(new[hi:hi + 128].mean()), hit=bool(alarm[lo:hi].any()),
                            target_hit1=bool(rank[0] == j), target_hit3=bool(j in rank[:3]),
                            joint_hit1=bool(alarm[lo:hi].any() and rank[0] == j),
                            out_of_valve_bounds_fraction=outside))
                    count += 1
    assert count == 480
    residuals.flush()
    pd.DataFrame(rows).to_csv(out / 'long_probe_cases.csv', index=False)


def cell_strength(cell):
    strength = json.loads((PREFLIGHT / 'strength.json').read_text())
    primary = strength['lambda_primary']
    if cell == 'physical-weak':
        return 'physical', strength['lambda_weak'], None
    if cell in ('physical', 'shuffled'):
        return cell, primary, None
    target_path = BASE / 'physical/edge_density.json'
    assert json.loads((BASE / 'physical/status.json').read_text())['status'] == 'COMPLETED'
    target = json.loads(target_path.read_text())['validation_known_expected']
    attempt = int(cell[-1]); history = []
    for n in range(1, attempt):
        folder = BASE / f'generic{n}'
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        history.append(dict(strength=json.loads((folder / 'cell_config.json').read_text())['lambda'],
                            density=json.loads((folder / 'edge_density.json').read_text())['validation_known_expected']))
    decision = density_matching_step(target, history, primary)
    assert decision['status'] == 'RUN', f'No additional generic fit permitted: {decision}'
    return 'generic', decision['next_strength'], dict(target_density=target, history=history, decision=decision)


def train(out, cell, data, matrices, inventory):
    variant, strength, matching = cell_strength(cell)
    cf.write_json(out / 'cell_config.json', dict(cell=cell, variant=variant,
        **{'lambda': strength}, matching=matching, seed=2021, updates=1152, train4_used=False))
    config = cf.backbone_config()
    cf.write_json(out / 'backbone_config.json', vars(config))
    starts = np.arange(0, 196608 - 2048 + 1, 128)
    pairs = np.concatenate([np.c_[np.full(len(starts), r), starts] for r in (1, 2)])
    np.save(out / 'training_windows.npy', pairs)
    model = optimizer = batch = rng = prior = None
    phase = 'build'
    begin = time.perf_counter()
    try:
        model, handles, digest = cf.build('frequency')
        assert digest == json.loads((PREFLIGHT / 'manifest.json').read_text())['initial_state_sha256']
        prior = LoopPrior(model, matrices, variant)
        main = [p for name, p in model.named_parameters() if 'mask_generator' not in name]
        optimizer = torch.optim.Adam([dict(params=main, lr=1e-4), dict(params=model.mask_generator.parameters(), lr=1e-5)])
        best, best_epoch, updates, history, times = float('inf'), None, 0, [], []
        for epoch in range(12):
            phase = f'train_epoch{epoch + 1}'
            order = np.random.default_rng(2021 + epoch).permutation(len(pairs))
            np.save(out / f'epoch{epoch + 1}_order.npy', order)
            losses = []
            for step, offset in enumerate(range(0, len(order), 32)):
                tick = time.perf_counter(); model.train()
                batch = torch.from_numpy(np.stack([mc.cell_inputs(data, 'zero', int(r), slice(int(a), int(a) + 2048))
                    for r, a in pairs[order[offset:offset + 32]]])).cuda()
                cf.seed(2021 + epoch * 100000 + step)
                rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
                optimizer.zero_grad(set_to_none=True)
                output, frequency, dc = model(batch)
                assert all(torch.isfinite(x).all() for x in (output, frequency, dc))
                rec, penalty = cf.target_loss(output, batch), prior.penalty()
                loss = rec + .005 * dc + strength * penalty
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step(); updates += 1
                losses.append([float(v.detach()) for v in (loss, rec, dc, penalty, norm)])
                times.append(time.perf_counter() - tick)
                prior.logits = None
                del output, frequency, dc, rec, penalty, loss, norm
                if updates == 20:
                    profile = dict(median_step_seconds=float(np.median(times[3:])),
                        projected_training_seconds=float(np.median(times[3:]) * 1152),
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
                    cf.write_json(out / 'profile.json', profile); print('PROFILE', profile, flush=True)
            phase = f'validation_epoch{epoch + 1}'
            values = [float(np.square(cf.normal_residuals(model, data, 'zero', r, *cf.SPLITS['validation']).astype(np.float64)).mean()) for r in (1, 2)]
            validation = float(np.mean(values)); assert np.isfinite(validation)
            average = np.mean(losses, axis=0)
            history.append(dict(epoch=epoch + 1, updates=updates, training_loss=float(average[0]),
                target_loss=float(average[1]), contrastive_loss=float(average[2]), prior_loss=float(average[3]),
                maximum_gradient_norm=float(np.max(losses, axis=0)[4]),
                validation1_mse=values[0], validation2_mse=values[1], validation_mse=validation))
            if validation < best:
                best, best_epoch = validation, epoch + 1
                torch.save(model.state_dict(), out / 'checkpoint.pt')
            cf.write_json(out / 'training.json', history); print(cell, history[-1], flush=True)
        assert updates == 1152
        fit_seconds = time.perf_counter() - begin
        del optimizer; optimizer = None
        model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
        before = cf.state_digest(model)
        phase = 'selected_normal_evaluation'; batch = rng = None
        cf.evaluate_normal(model, data, 'zero', cell, out)
        phase = 'selected_density'
        density = selected_density(model, prior, data, out)
        if variant == 'generic':
            after = matching['history'] + [dict(strength=strength, density=density['validation_known_expected'])]
            decision = density_matching_step(matching['target_density'], after,
                json.loads((PREFLIGHT / 'strength.json').read_text())['lambda_primary'])
            cf.write_json(out / 'matching_after.json', dict(history=after, decision=decision))
        phase = 'long_probes'
        long_probes(model, data, cell, out)
        assert before == cf.state_digest(model) and all(p.grad is None for p in model.parameters())
        cf.verify_source_inventory(inventory)
        cf.write_json(out / 'manifest.json', dict(cell=cell, variant=variant, strength=strength, seed=2021,
            initial_state_sha256=digest, selected_state_sha256=before, updates=updates,
            parameters=sum(p.numel() for p in model.parameters()), best_epoch=best_epoch, best_validation_mse=best,
            checkpoint_sha256=cf.sha(out / 'checkpoint.pt'), fit_seconds=fit_seconds,
            elapsed_seconds=time.perf_counter() - begin, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu=torch.cuda.get_device_name(0), source_sha256=inventory, attack_data_used=False, train4_used=False))
        prior.remove()
        for handle in handles:
            handle.remove()
    except Exception:
        if model is not None:
            torch.save(dict(phase=phase, model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                            batch=batch, pre_forward_rng=rng), out / 'failure_state.pt')
        raise


def reference(out, data, matrices):
    model, handles, _ = cf.build('frequency')
    prior = LoopPrior(model, matrices, 'physical')
    os.symlink(ANCHOR / 'checkpoint.pt', out / 'checkpoint.pt')
    model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
    before = cf.state_digest(model)
    cf.evaluate_normal(model, data, 'zero', 'reference', out)
    assert np.array_equal(np.load(out / 'validation1_residuals.npy'), np.load(ANCHOR / 'validation1_residuals.npy'))
    selected_density(model, prior, data, out)
    long_probes(model, data, 'reference', out)
    assert before == cf.state_digest(model)
    cf.write_json(out / 'manifest.json', dict(no_training=True, source_checkpoint=str(ANCHOR / 'checkpoint.pt'),
        selected_state_sha256=before, anchor_manifest_sha256=cf.sha(ANCHOR / 'manifest.json'),
        exact_validation1_anchor_replay=True, attack_data_used=False, train4_used=False))
    prior.remove()
    for handle in handles:
        handle.remove()


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--reference', action='store_true')
    action.add_argument('--cell', choices=CELLS)
    args = parser.parse_args()
    mc.configure_shared_trainer()
    name = 'preflight' if args.preflight else 'reference' if args.reference else args.cell
    freeze = HERE / ('LOOP_PREFLIGHT_FREEZE.json' if args.preflight else 'LOOP_FREEZE.json')
    out = BASE / name; out.mkdir(parents=True, exist_ok=False)
    cf.write_json(out / 'status.json', dict(status='RUNNING', host=os.uname().nodename))
    begin = time.perf_counter()
    try:
        check_freeze(freeze)
        if not args.preflight:
            assert json.loads((PREFLIGHT / 'status.json').read_text())['status'] == 'COMPLETED'
        inventory = snapshot(out, freeze)
        original_infer = cf.infer
        def recorded_infer(model, values, rng_seed):
            try:
                return original_infer(model, values, rng_seed)
            except Exception:
                np.savez(out / 'failed_forward.npz', input=values, rng=rng_seed)
                raise
        cf.infer = recorded_infer
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        data, _ = cf.load_cache()
        matrices = design(out)
        if args.preflight:
            preflight(out, data, matrices)
        elif args.reference:
            reference(out, data, matrices)
        else:
            train(out, args.cell, data, matrices, inventory)
        check_freeze(freeze); cf.verify_source_inventory(inventory)
        cf.write_json(out / 'status.json', dict(status='COMPLETED', elapsed_seconds=time.perf_counter() - begin))
    except Exception:
        cf.write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
