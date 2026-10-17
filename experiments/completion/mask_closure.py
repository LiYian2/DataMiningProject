"""Three missing fits completing the frozen 3-mask by 2-input comparison.

Reuse the earlier numerical trainer unchanged. The explicit bindings below add a
zero-extra input option and separate preflight/freeze paths; old files stay intact.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
import context_factorial as cf

BASE = ROOT / 'results/completion/mask-v1'
PREFLIGHT = BASE / 'preflight'
FREEZE = HERE / 'MASK_FREEZE.json'
NEW = ('shared-zero', 'independent-zero', 'independent-real')
ALL = tuple(f'{mask}-{context}' for mask in ('frequency', 'shared', 'independent')
            for context in ('zero', 'real'))
ANCHORS = {
    'frequency-zero': ROOT / 'results/evidence_paths/reference-2021-v1',
    'frequency-real': ROOT / 'results/evidence_paths/factorial-frequency-real-2021-v1',
    'shared-real': ROOT / 'results/evidence_paths/factorial-shared-real-2021-v1',
}


def cell_inputs(data, context, record, indices):
    value = np.array(data[record][indices], dtype=np.float32, order='C', copy=True)
    assert context in ('zero', 'real')
    if context == 'zero':
        value[..., 29:] = 0
    assert value.shape[-1] == 50 and np.isfinite(value).all()
    assert np.all(value[..., 32:] == 0)
    return value


def configure_shared_trainer():
    cf.cell_inputs = cell_inputs
    cf.PREFLIGHT = PREFLIGHT
    cf.FREEZE = FREEZE


def check_freeze():
    frozen = json.loads(FREEZE.read_text())
    for relative, digest in frozen['source'].items():
        assert cf.sha(ROOT / relative) == digest, relative
    for relative, digest in frozen['anchors'].items():
        assert cf.sha(ROOT / relative) == digest, relative
    return frozen


def snapshot(out):
    inventory = cf.snapshot_sources(out)
    for path in (HERE / 'MASK_PROTOCOL.md', FREEZE):
        relative = path.relative_to(ROOT)
        destination = out / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        inventory[str(relative)] = cf.sha(path)
    cf.write_json(out / 'source_inventory.json', inventory)
    return inventory


def preflight(out, data):
    rows, rng = [], None
    model = tensor = before_rng = None
    phase = 'initial_forward'
    try:
        for cell in ALL:
            phase = 'initial_forward'
            mask, context = cell.split('-')
            model, handles, digest = cf.build(mask)
            values = cell_inputs(data, context, 1, np.arange(4096).reshape(2, 2048))
            tensor = torch.from_numpy(values).cuda()
            mass = []
            for attention, _ in model.frequency_transformer.transformer.layers:
                handles.append(attention.fn.register_forward_hook(lambda module, args, output:
                    mass.append(float((output[1] * (model.mask_generator.last_mask[:, None] == 0))
                                      .sum(-1).max().detach()))))
            model.train(); model.zero_grad(set_to_none=True); cf.seed(2021)
            before_rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
            output, frequency, dc = model(tensor)
            assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
            after = torch.cuda.get_rng_state()
            if rng is None:
                rng = after
            else:
                assert torch.equal(rng, after)
            sampled = model.mask_generator.last_mask.reshape(2, model.mask_generator.patch_count, 50, 50)
            assert torch.all(sampled.diagonal(dim1=-2, dim2=-1) == 1)
            if mask == 'shared':
                assert torch.equal(sampled, sampled[:, :1].expand_as(sampled))
            if mask == 'independent':
                phase = 'independent_context_replacement'
                assert torch.equal(sampled, torch.eye(50, device='cuda').expand_as(sampled))
            loss = cf.target_loss(output, tensor) + .005 * dc
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            assert mass and max(mass) == 0
            row = dict(cell=cell, parameters=sum(p.numel() for p in model.parameters()),
                       parameters_with_gradient=sum(p.numel() for p in model.parameters() if p.grad is not None),
                       initial_state_sha256=digest, loss=float(loss.detach()), gradient_norm=float(norm),
                       blocked_attention_mass_max=max(mass), matching_rng=True)
            model.zero_grad(set_to_none=True)
            if mask == 'independent':
                first = cell_inputs(data, 'zero', 1, slice(0, 2048))
                second = cell_inputs(data, 'real', 1, slice(0, 2048))
                a, _, _ = cf.infer(model, first, 2021)
                b, _, _ = cf.infer(model, second, 2021)
                row['target_output_invariant_to_extra_context'] = bool(np.array_equal(a, b))
                if not row['target_output_invariant_to_extra_context']:
                    np.savez(out / 'failed_context_replacement.npz', zero_input=first,
                             real_input=second, zero_residual=a, real_residual=b, rng=2021)
                assert row['target_output_invariant_to_extra_context']
            if cell in ANCHORS:
                phase = 'anchor_replay'
                folder = ANCHORS[cell]
                model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True))
                actual = cf.normal_residuals(model, data, context, 1, *cf.SPLITS['validation'])
                expected = np.load(folder / 'validation1_residuals.npy')
                row['anchor_validation1_exact'] = bool(np.array_equal(actual, expected))
                if not row['anchor_validation1_exact']:
                    np.save(out / 'failed_anchor_actual.npy', actual)
                    np.save(out / 'failed_anchor_expected.npy', expected)
                    np.save(out / 'failed_anchor_inputs.npy', cell_inputs(data, context, 1,
                            slice(*cf.SPLITS['validation'])))
                assert row['anchor_validation1_exact'], cell
            rows.append(row)
            cf.write_json(out / 'checks.json', rows)
            for handle in handles:
                handle.remove()
            del model, tensor, output, frequency, dc, sampled, loss, norm
            model = tensor = None
            gc.collect(); torch.cuda.empty_cache()
        assert len({row['initial_state_sha256'] for row in rows}) == 1
        # Fixed independent masks intentionally disable trainable edge gradients.
        assert len({row['parameters'] for row in rows}) == 1
        cf.write_json(out / 'manifest.json', dict(cells=ALL,
            initial_state_sha256=rows[0]['initial_state_sha256'],
            cache_manifest_sha256=cf.sha(cf.CACHE / 'manifest.json'), no_optimizer_updates=True))
    except Exception:
        if model is not None:
            torch.save(dict(cell=cell, phase=phase, model=model.state_dict(),
                            initial_probe_batch=tensor, initial_probe_rng=before_rng,
                            anchor=str(ANCHORS.get(cell, '')),
                            replay_rng='2021 + record*100000 + absolute_start//2048'),
                       out / 'failure_state.pt')
        raise


def trained_independence(out, data, cell):
    if not cell.startswith('independent-'):
        return
    model, handles, _ = cf.build('independent')
    model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
    before = cf.state_digest(model)
    a, _, _ = cf.infer(model, cell_inputs(data, 'zero', 3, slice(0, 2048)), 302021)
    b, _, _ = cf.infer(model, cell_inputs(data, 'real', 3, slice(0, 2048)), 302021)
    exact = bool(np.array_equal(a, b))
    cf.write_json(out / 'trained_independence.json', dict(exact=exact,
        max_absolute_difference=float(np.max(np.abs(a-b))), window=0, record=3, rng=302021,
        state_unchanged=before == cf.state_digest(model)))
    if not exact:
        np.save(out / 'failed_independence_zero.npy', a)
        np.save(out / 'failed_independence_real.npy', b)
    assert exact and before == cf.state_digest(model)
    for handle in handles:
        handle.remove()


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--cell', choices=NEW)
    args = parser.parse_args()
    configure_shared_trainer()
    out = PREFLIGHT if args.preflight else BASE / args.cell
    out.mkdir(parents=True, exist_ok=False)
    cf.write_json(out / 'status.json', dict(status='RUNNING', host=os.uname().nodename))
    start = time.perf_counter()
    try:
        check_freeze()
        inventory = snapshot(out)
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        data, _ = cf.load_cache()
        if args.preflight:
            preflight(out, data)
        else:
            cf.train_cell(out, args.cell, data, inventory)
            trained_independence(out, data, args.cell)
        check_freeze(); cf.verify_source_inventory(inventory)
        cf.write_json(out / 'status.json', dict(status='COMPLETED', elapsed_seconds=time.perf_counter()-start))
    except Exception:
        cf.write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
