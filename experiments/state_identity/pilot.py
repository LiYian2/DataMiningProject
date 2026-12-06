"""One frozen 2x2 normal-only pilot; never reads attack data or train4."""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
from reference import state_digest
from path_pilot import evaluate, infer_period, set_selected_targets
from common import DATA, SPLITS, WIDTH, inputs, load_arrays, sha, write_json
from train_catch import backbone_config
from trained_mask import CATCHModel, seed
from trained_mask_model import install_control
from strict_mask_screen import strict_attention
from target_paths import install_target_paths, selected_loss
from adapter import install_conditioning

ARMS = ('00', '10', '01', '11')
OUT = ROOT / 'results/state_identity'


def freeze(out):
    inventory = json.loads((HERE / 'FREEZE.json').read_text())
    for category, files in inventory.items():
        for relative, expected in files.items():
            path = ROOT / relative
            assert sha(path) == expected, f'Frozen {category} changed: {relative}'
            if category == 'source':
                target = out / 'source' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    shutil.copyfile(HERE / 'FREEZE.json', out / 'FREEZE.json')
    write_json(out / 'provenance.json', dict(
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        freeze_sha256=sha(HERE / 'FREEZE.json'), host=os.uname().nodename,
        attack_data_used=False, train4_used=False))


def build(arm):
    seed(2021)
    model = CATCHModel(backbone_config())
    original = state_digest(model)
    expected = json.loads((ROOT / 'results/evidence_paths/reference-2021-v1/manifest.json').read_text())
    assert original == expected['initial_state_sha256']
    install_control(model, 'frequency')
    install_target_paths(model, content='hidden', stats='fixed')
    handles = install_conditioning(model, identity=arm[0] == '1', state=arm[1] == '1')
    digest = state_digest(model)
    model.cuda()
    handles += strict_attention(model)
    assert sum(p.numel() for p in model.parameters()) == 386735936
    return model, handles, digest


def preflight(out, real, noise, failure_context):
    rows, initial, after_rng, first_predictions = [], None, None, {}
    x = inputs(real, noise, 'existing', 1, np.arange(2 * WIDTH).reshape(2, WIDTH))
    for arm in ARMS:
        model, handles, digest = build(arm)
        initial = initial or digest
        assert digest == initial
        tensor = torch.from_numpy(x).cuda()
        js = torch.tensor([0, 9], device='cuda')
        failure_context.update(model=model, batch=tensor, arm=arm, phase='initial_backward',
                               initial_state_sha256=digest, selected_targets=js)
        selected_rows = torch.arange(2, device='cuda')
        captured, blocked = {}, []

        def capture_input(name):
            def capture(_module, args):
                captured[name] = args[0].detach().clone()
            return capture

        for name in ('mask_generator', 'frequency_transformer'):
            handles.append(getattr(model, name).register_forward_pre_hook(capture_input(name)))
        for attention, _ in model.frequency_transformer.transformer.layers:
            handles.append(attention.fn.register_forward_hook(lambda _module, _args, result:
                blocked.append(float((result[1] * (model.mask_generator.last_mask[:, None] == 0))
                                     .sum(-1).max().detach()))))
        model.train()
        set_selected_targets(model, js)
        seed(81021)
        failure_context['pre_forward_rng'] = dict(cpu=torch.get_rng_state(),
                                                  cuda=torch.cuda.get_rng_state_all(), selected_targets=js)
        output, frequency, dc = model(tensor)
        assert torch.equal(captured['mask_generator'], captured['frequency_transformer'])
        assert all(torch.isfinite(v).all() for v in (output, frequency, dc))
        current_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
        if after_rng is None:
            after_rng = current_rng
        else:
            assert all(torch.equal(a, b) for a, b in zip(after_rng, current_rng))
        loss = selected_loss(output, tensor, js) + .005 * dc
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        adapter = model.state_identity
        id_grad = float(adapter.target_residual.weight.grad.abs().max())
        state_grad = float(adapter.state_projection.weight.grad.abs().max())
        token_grad = float(adapter.mask_token.grad.abs().max())
        assert (id_grad > 0) == (arm[0] == '1')
        assert (state_grad > 0) == (arm[1] == '1')
        assert token_grad > 0 and max(blocked) == 0
        model.zero_grad(set_to_none=True)
        model.eval()
        flags = [p.requires_grad for p in model.parameters()]
        with torch.inference_mode():
            seed(81022)
            set_selected_targets(model, js)
            failure_context.update(phase='initial_invariance', seed=81022,
                pre_forward_rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
            clean = tuple(v.clone() for v in model(tensor))
            clean_features = adapter.last_features.clone()
            assert torch.all(clean_features[selected_rows, js] == 0)
            assert torch.all(clean_features[:, 29:] == 0)
            assert torch.all(model.revin_layer.mean[selected_rows, 0, js] == 0)
            assert torch.all(model.revin_layer.stdev[selected_rows, 0, js] == 1)
            if arm[0] == '0':
                first_predictions[arm[1]] = tuple(v.cpu().clone() for v in clean)
            else:
                assert all(torch.equal(a.cpu(), b) for a, b in zip(clean, first_predictions[arm[1]]))
            for replacement in ('shift', 'waveform'):
                changed = tensor.clone()
                if replacement == 'shift':
                    changed[selected_rows, :, js] += 3
                else:
                    wave = torch.sin(torch.arange(WIDTH, device='cuda') * .031)
                    changed[selected_rows, :, js] = 7 * wave[None, :] - 2
                seed(81022)
                set_selected_targets(model, js)
                failure_context.update(replacement=replacement, changed_batch=changed)
                altered = model(changed)
                assert all(torch.equal(a, b) for a, b in zip(clean, altered))
                assert torch.equal(clean_features, adapter.last_features)
            # Verify that the ID pathway can alter actual output, then restore it.
            identity_delta = None
            if arm[0] == '1':
                failure_context.update(phase='identity_path', replacement=None, changed_batch=tensor)
                adapter.target_residual.weight[js] = torch.linspace(-.1, .1, 512, device='cuda')
                seed(81022)
                set_selected_targets(model, js)
                shifted_id = model(tensor)[0]
                identity_delta = float((shifted_id - clean[0]).abs().max())
                assert identity_delta > 0
                adapter.target_residual.weight.zero_()
        assert [p.requires_grad for p in model.parameters()] == flags
        assert state_digest(model) == digest
        row = dict(arm=arm, parameters=sum(p.numel() for p in model.parameters()),
                   initial_state_sha256=digest, loss=float(loss.detach()), gradient_norm=float(norm),
                   id_gradient_max=id_grad, state_gradient_max=state_grad, token_gradient_max=token_grad,
                   blocked_attention_mass_max=max(blocked), conditioning_inputs_equal=True,
                   target_replacements_exact=True, paired_initial_id_forward_exact=True,
                   state_unchanged=True, identity_path_output_change=identity_delta)
        rows.append(row)
        write_json(out / 'checks.json', rows)
        print('PREFLIGHT', row, flush=True)
        for handle in handles:
            handle.remove()
        failure_context.clear()
        del model, adapter, tensor, output, frequency, dc, loss, norm, clean, altered, changed
        gc.collect()
        torch.cuda.empty_cache()
    write_json(out / 'matching.json', dict(same_initial_state=True, same_rng_consumption=True))


def check_trained_exclusion(model, real, noise, out, failure_context):
    """All 15 target choices, paired actual forwards after fitting, no gradients."""
    x = inputs(real, noise, 'existing', 1, slice(*SPLITS['validation']))[:WIDTH]
    tensor = torch.from_numpy(np.stack([x] * 15)).cuda()
    js = torch.arange(15, device='cuda')
    model.eval()
    with torch.inference_mode():
        seed(81023)
        set_selected_targets(model, js)
        failure_context.update(model=model, batch=tensor.clone(), selected_targets=js,
            phase='trained_invariance', seed=81023,
            pre_forward_rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
        clean = tuple(v.clone() for v in model(tensor))
        features = model.state_identity.last_features.clone()
        wave = torch.cos(torch.arange(WIDTH, device='cuda') * .071)
        tensor[js, :, js] = 5 * wave[None, :] + js[:, None] * .1
        seed(81023)
        set_selected_targets(model, js)
        failure_context['changed_batch'] = tensor
        replaced = model(tensor)
        assert all(torch.equal(a, b) for a, b in zip(clean, replaced))
        assert torch.equal(features, model.state_identity.last_features)
    write_json(out / 'target_exclusion.json', dict(targets=15, actual_forward_exact=True,
        compared=['entire_prediction', 'complex_frequency', 'contrastive_loss', 'visible_state']))
    failure_context.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    assert args.preflight != bool(args.arm)
    out = OUT / ('preflight-v1' if args.preflight else f'{args.arm}-2021-v1')
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'status.json', dict(status='RUNNING', host=os.uname().nodename))
    model = optimizer = batch = before_rng = None
    failure_context = {}
    begin = time.perf_counter()
    try:
        freeze(out)
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        real, noise = load_arrays()
        if args.preflight:
            preflight(out, real, noise, failure_context)
            write_json(out / 'status.json', dict(status='COMPLETED', elapsed_seconds=time.perf_counter()-begin))
            return
        check = OUT / 'preflight-v1'
        assert json.loads((check / 'status.json').read_text())['status'] == 'COMPLETED'
        assert sha(check / 'FREEZE.json') == sha(HERE / 'FREEZE.json')
        model, handles, digest = build(args.arm)
        write_json(out / 'backbone_config.json', vars(backbone_config()))
        main_params = [p for n, p in model.named_parameters() if 'mask_generator' not in n]
        optimizer = torch.optim.Adam([dict(params=main_params, lr=1e-4),
                                      dict(params=model.mask_generator.parameters(), lr=1e-5)])
        starts = np.arange(0, SPLITS['fit'][1]-WIDTH+1, 128)
        pairs = np.concatenate([np.c_[np.full(len(starts), r), starts] for r in (1, 2)])
        np.save(out / 'training_windows.npy', pairs)
        history, best, best_epoch, updates = [], float('inf'), None, 0
        for epoch in range(12):
            tick = time.perf_counter()
            order = np.random.default_rng(2021+epoch).permutation(len(pairs))
            selected = np.arange(len(order)) % 15
            np.savez(out / f'epoch{epoch+1}_order.npz', order=order, selected_targets=selected)
            losses = []
            for step, offset in enumerate(range(0, len(order), 32)):
                model.train()
                block = [inputs(real, noise, 'existing', int(r), slice(int(a), int(a)+WIDTH))
                         for r, a in pairs[order[offset:offset+32]]]
                batch = torch.from_numpy(np.stack(block)).cuda()
                js = torch.as_tensor(selected[offset:offset+32], device='cuda')
                set_selected_targets(model, js)
                seed(2021+epoch*100000+step)
                before_rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), selected_targets=js)
                optimizer.zero_grad(set_to_none=True)
                output, frequency, dc = model(batch)
                assert all(torch.isfinite(v).all() for v in (output, frequency, dc))
                rec = selected_loss(output, batch, js)
                loss = rec + .005 * dc
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                losses.append([float(loss.detach()), float(rec.detach()), float(dc.detach()), float(norm)])
                del output, frequency, dc, rec, loss, norm
            values = [float(np.square(infer_period(model, real, noise, r, *SPLITS['validation'])
                                      .astype(np.float64)).mean()) for r in (1, 2)]
            validation = float(np.mean(values))
            assert np.isfinite(validation)
            history.append(dict(epoch=epoch+1, updates=updates, training_loss=float(np.mean(losses, axis=0)[0]),
                target_loss=float(np.mean(losses, axis=0)[1]), contrastive_loss=float(np.mean(losses, axis=0)[2]),
                maximum_gradient_norm=float(np.max(losses, axis=0)[3]), validation1_mse=values[0],
                validation2_mse=values[1], validation_mse=validation, epoch_seconds=time.perf_counter()-tick))
            if validation < best:
                best, best_epoch = validation, epoch+1
                torch.save(model.state_dict(), out / 'checkpoint.pt')
            write_json(out / 'training.json', history)
            print(args.arm, history[-1], flush=True)
        assert updates == 1152
        fit_seconds = time.perf_counter()-begin
        del optimizer
        optimizer = None
        model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
        before_eval = state_digest(model)
        flags = [p.requires_grad for p in model.parameters()]
        check_trained_exclusion(model, real, noise, out, failure_context)
        evaluate(model, real, noise, out, args.arm)
        assert state_digest(model) == before_eval
        assert [p.requires_grad for p in model.parameters()] == flags
        write_json(out / 'manifest.json', dict(arm=args.arm, seed=2021, initial_state_sha256=digest,
            parameters=sum(p.numel() for p in model.parameters()), updates=updates, best_epoch=best_epoch,
            best_validation_mse=best, fit_seconds=fit_seconds, elapsed_seconds=time.perf_counter()-begin,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__, python_version=sys.version,
            checkpoint_sha256=sha(out / 'checkpoint.pt'), freeze_sha256=sha(HERE / 'FREEZE.json'),
            case_specs_sha256=sha(ROOT / 'results/observability/hai-cpu-v1/case_specs.json'),
            directions_sha256=sha(ROOT / 'results/observability/hai-cpu-v1/directions.npz'),
            target_exclusion_verified=True, evaluation_state_unchanged=True,
            attack_data_used=False, train4_used=False))
        for handle in handles:
            handle.remove()
        write_json(out / 'status.json', dict(status='COMPLETED'))
    except Exception:
        write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        if failure_context:
            model, batch = failure_context['model'], failure_context['batch']
            before_rng = failure_context.get('pre_forward_rng')
            torch.save({k: v for k, v in failure_context.items() if k != 'model'}, out / 'failure_probe.pt')
        if model is not None:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                            batch=batch, pre_forward_rng=before_rng), out / 'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
