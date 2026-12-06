"""Explicit, temporary bindings around the unchanged historical implementation."""
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from freeze import ROOT, FREEZE, OLD_PREFLIGHT, sha, verify

sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
import context_factorial as cf
import evaluate_factorial as ef
import trained_mask as tm
from trained_mask_model import install_control

EVALUATION_SEED = 2021
NEW_SEEDS = (3021, 4021)
OUT = ROOT / 'results/repeatability'


@contextmanager
def bind(module, **values):
    """Restore every mutated global even after training or evaluation fails."""
    original = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(module, name, value)


def cell_folder(training_seed, cell):
    assert training_seed in NEW_SEEDS and cell in cf.CELLS
    return OUT / 'cells' / str(training_seed) / f'{cell}-v1'


def rng_digest():
    return {
        'cpu': hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        'cuda': [hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
                 for state in torch.cuda.get_rng_state_all()],
    }


def seeded_model(config, mode, training_seed, *, cuda=True):
    """Same constructor and pre-control digest as initial_model, with explicit seed."""
    tm.seed(training_seed)
    model = tm.CATCHModel(config)
    digest = cf.state_digest(model)
    install_control(model, mode)
    return (model.cuda() if cuda else model), digest


def seeded_build(training_seed, expected=None):
    def build(mode):
        model, digest = seeded_model(cf.backbone_config(), mode, training_seed)
        assert sum(parameter.numel() for parameter in model.parameters()) == 386726720
        if expected is not None:
            assert digest == expected, 'Training initialization differs from preflight.'
        return model, cf.strict_attention(model), digest
    return build


def snapshot(out, frozen):
    inventory = dict(frozen['source_sha256'])
    inventory[str(FREEZE.relative_to(ROOT))] = sha(FREEZE)
    for relative, digest in inventory.items():
        path = ROOT / relative
        assert sha(path) == digest
        destination = out / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        assert sha(destination) == digest
    cf.write_json(out / 'source_inventory.json', inventory)
    return inventory


def preflight(out, data, training_seed, inventory):
    """Check the old 2021 digest, then four paired cells at the requested new seed."""
    out.mkdir(parents=True, exist_ok=False)
    cf.write_json(out / 'status.json', {'status': 'RUNNING'})
    cf.write_json(out / 'source_inventory.json', inventory)
    original = json.loads((ROOT / OLD_PREFLIGHT / 'manifest.json').read_text())
    anchor, old_digest = seeded_model(cf.backbone_config(), 'frequency', 2021, cuda=False)
    assert old_digest == original['initial_state_sha256']
    del anchor
    gc.collect()
    expected_digest, expected_rng, rows = None, None, []
    indices = np.arange(2 * cf.WIDTH).reshape(2, cf.WIDTH)
    model = tensor = before_rng = None
    try:
        for cell in cf.CELLS:
            mode, context = cell.split('-')
            values = cf.cell_inputs(data, context, 1, indices)
            assert np.array_equal(values[..., :29], data[1][indices][..., :29])
            if context == 'copy':
                assert np.array_equal(values[..., 29:32], values[..., :3])
                for target in range(15):
                    changed = cf.shift_target(values[0], context, target, 1, 960, 1088)
                    assert np.array_equal(changed[:, 29:32], changed[:, :3])
            model, handles, digest = seeded_build(training_seed)(mode)
            assert digest != old_digest, 'Requested training seed still initialized as 2021.'
            expected_digest = expected_digest or digest
            assert digest == expected_digest
            blocked = []
            for attention, _ in model.frequency_transformer.transformer.layers:
                handles.append(attention.fn.register_forward_hook(
                    lambda module, args, output: blocked.append(float(
                        (output[1] * (model.mask_generator.last_mask[:, None] == 0)).sum(-1).max().detach()))))
            tensor = torch.from_numpy(values).cuda()
            model.train()
            model.zero_grad(set_to_none=True)
            tm.seed(training_seed)
            before_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
            output, frequency, dc = model(tensor)
            assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
            altered = output.detach().clone()
            altered[:, :, 15:] += 100
            assert torch.equal(tm.target_loss(output.detach(), tensor), tm.target_loss(altered, tensor))
            sampled = model.mask_generator.last_mask.reshape(2, model.mask_generator.patch_count, 50, 50)
            assert torch.all(sampled.diagonal(dim1=-2, dim2=-1) == 1)
            if mode == 'shared':
                assert torch.equal(sampled, sampled[:, :1].expand_as(sampled))
            after_rng = rng_digest()
            expected_rng = expected_rng or after_rng
            assert after_rng == expected_rng, 'Cells consume different forward randomness.'
            loss = tm.target_loss(output, tensor) + .005 * dc
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            assert blocked and max(blocked) == 0
            rows.append({'cell': cell, 'training_seed': training_seed,
                'initial_state_sha256': digest, 'old_2021_state_sha256': old_digest,
                'forward_rng': after_rng, 'blocked_attention_mass_max': max(blocked),
                'parameters_with_gradient': sum(p.numel() for p in model.parameters() if p.grad is not None),
                'loss': float(loss.detach()), 'gradient_norm': float(norm)})
            cf.write_json(out / 'checks.json', rows)
            for handle in handles:
                handle.remove()
            del model, tensor, output, frequency, dc, altered, sampled, loss, norm
            model = tensor = None
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        if model is not None:
            torch.save({'model': model.state_dict(), 'batch': tensor, 'pre_forward_rng': before_rng},
                       out / 'failure_state.pt')
        cf.write_json(out / 'status.json', {'status': 'FAILED', 'training_seed': training_seed,
                                           'completed_checks': len(rows), 'no_optimizer_updates': True})
        raise
    assert len({row['parameters_with_gradient'] for row in rows}) == 1
    cf.write_json(out / 'manifest.json', {'training_seed': training_seed,
        'initial_state_sha256': expected_digest, 'old_2021_state_sha256': old_digest,
        'cache_manifest_sha256': sha(cf.CACHE / 'manifest.json'),
        'no_optimizer_updates': True, 'all_four_cells_checked': True})
    cf.write_json(out / 'status.json', {'status': 'COMPLETED'})
    return expected_digest


@contextmanager
def training_bindings(training_seed, preflight_folder, initial_digest, rng_rows):
    """Train under a new seed; all evaluation inside the legacy trainer stays at 2021."""
    original_normal = cf.normal_residuals
    original_evaluate = cf.evaluate_normal
    original_loss = cf.target_loss

    def fixed_normal(*args, **kwargs):
        with bind(cf, SEED=EVALUATION_SEED):
            return original_normal(*args, **kwargs)

    def fixed_evaluate(*args, **kwargs):
        with bind(cf, SEED=EVALUATION_SEED):
            return original_evaluate(*args, **kwargs)

    def audited_seed(value):
        tm.seed(value)
        rng_rows.append({'update': len(rng_rows) + 1, 'seed': int(value), 'before': rng_digest()})

    def audited_loss(*args, **kwargs):
        assert rng_rows and 'after' not in rng_rows[-1]
        rng_rows[-1]['after'] = rng_digest()
        return original_loss(*args, **kwargs)

    with bind(cf, SEED=training_seed, PREFLIGHT=preflight_folder,
              build=seeded_build(training_seed, initial_digest),
              normal_residuals=fixed_normal, evaluate_normal=fixed_evaluate,
              seed=audited_seed, target_loss=audited_loss):
        yield


def finalize_cell_metadata(folder, training_seed, rng_rows):
    """Correct legacy reporting fields; the actual inference was already fixed at 2021."""
    expected = [training_seed + epoch * 100000 + step for epoch in range(12) for step in range(96)]
    assert len(rng_rows) == 1152
    assert [row['seed'] for row in rng_rows] == expected
    assert all('after' in row for row in rng_rows)
    cf.write_json(folder / 'training_rng.json', rng_rows)
    changed = []
    for name in ('cell_config.json', 'manifest.json'):
        document = json.loads((folder / name).read_text())
        assert document['seed'] == training_seed and document['evaluation_rng_base'] == training_seed
        changed.append({'file': name, 'field': 'evaluation_rng_base',
                        'legacy_reported': document['evaluation_rng_base'], 'actual': EVALUATION_SEED})
        document['evaluation_rng_base'] = EVALUATION_SEED
        document['repeatability_freeze_sha256'] = sha(FREEZE)
        document['training_rng_sha256'] = sha(folder / 'training_rng.json')
        if name == 'manifest.json':
            document['uncertainty_scope'] = 'One paired training-seed replicate; aggregate only after all three seeds are complete.'
        cf.write_json(folder / name, document)
    cf.write_json(folder / 'adapter_ledger.json', {
        'training_seed': training_seed, 'evaluation_rng_base': EVALUATION_SEED,
        'temporary_globals': ['context_factorial.SEED', 'context_factorial.PREFLIGHT',
            'context_factorial.build', 'context_factorial.normal_residuals',
            'context_factorial.evaluate_normal', 'context_factorial.seed', 'context_factorial.target_loss'],
        'all_globals_restored': True, 'metadata_corrections': changed,
        'array_or_metric_adjustments': False,
        'epoch_order_sha256': {str(epoch): sha(folder / f'epoch{epoch}_order.npy') for epoch in range(1, 13)},
        'training_windows_sha256': sha(folder / 'training_windows.npy'),
        'checkpoint_selection': 'Normal validation MSE, inference RNG fixed at 2021.',
    })


def verify_pair(folders):
    manifests = [json.loads((folder / 'manifest.json').read_text()) for folder in folders]
    ledgers = [json.loads((folder / 'adapter_ledger.json').read_text()) for folder in folders]
    assert len({row['initial_state_sha256'] for row in manifests}) == 1
    assert len({row['training_rng_sha256'] for row in manifests}) == 1
    assert all(row['epoch_order_sha256'] == ledgers[0]['epoch_order_sha256'] for row in ledgers)
    assert len({row['training_windows_sha256'] for row in ledgers}) == 1
    assert all(row['updates'] == 1152 and row['evaluation_rng_base'] == 2021 for row in manifests)
    return {'initial_state_sha256': manifests[0]['initial_state_sha256'],
            'training_rng_sha256': manifests[0]['training_rng_sha256'],
            'epoch_order_sha256': ledgers[0]['epoch_order_sha256'],
            'training_windows_sha256': ledgers[0]['training_windows_sha256']}
