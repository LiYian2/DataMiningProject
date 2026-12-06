"""Paired replay of the captured training failure; no training or label tuning.

CPU mode checks the actual small mask fixture. GPU mode restores the full model,
input and pre-forward RNG, then checks repaired loss and parameter gradients.
Optimizer state was not captured: this is not a resumed optimization trajectory.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as benchmark
from controls import IdentityRevIN
from provenance import read_provenance
from stable_mask import install_stable_mask
from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator
from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
from ts_benchmark.baselines.catch.utils.fre_rec_loss import frequency_loss


def finite(tensor):
    return bool(torch.isfinite(tensor).all())


def component_check(source, device):
    fixture = torch.load(source/'mask_failure.pt', map_location='cpu', weights_only=True)
    x = fixture['input'].to(device)
    module = channel_mask_generator(x.shape[-1]//2, x.shape[1]).to(device)
    module.load_state_dict(fixture['state'])
    original_forward = module.forward
    rows = []
    for scale in (1., .25):
        row = {'input_scale': scale}
        outputs, gradients = [], []
        for repaired in (False, True):
            module.forward = original_forward
            if repaired:
                install_stable_mask(module)
            module.zero_grad(set_to_none=True)
            value = (x * scale).detach().requires_grad_()
            torch.manual_seed(2021)
            output = module(value)
            weights = torch.linspace(.1, 1., output.numel(), device=device).reshape_as(output)
            (output * weights).sum().backward()
            key = 'stable' if repaired else 'original'
            row[key] = {'mask_finite': finite(output), 'input_gradient_finite': finite(value.grad),
                        'weight_gradient_finite': finite(module.generator[0].weight.grad)}
            outputs.append(output.detach())
            gradients.append(value.grad.detach())
        if all(finite(o) for o in outputs):
            row['hard_masks_equal'] = bool(torch.equal(*outputs))
            row['max_input_gradient_difference'] = (gradients[0]-gradients[1]).abs().max().item()
        assert all(row['stable'].values()), row
        if scale == 1.:
            assert not row['original']['mask_finite'], 'Captured component failure did not reproduce'
        else:
            assert all(row['original'].values()) and row['hard_masks_equal'], row
        rows.append(row)
    return rows


def full_check(source):
    assert torch.cuda.is_available(), 'Full replay requires a Slurm GPU allocation'
    from ts_benchmark.utils.random_utils import fix_random_seed
    fix_random_seed(2021)
    fixture = torch.load(source/'failure_replay.pt', map_location='cpu', weights_only=True)
    config = json.loads((source/'metadata.json').read_text())['hyperparameters']
    config['c_in'] = fixture['input'].shape[-1]
    config = SimpleNamespace(**config)
    model = CATCHModel(config).cuda()
    model.revin_layer = IdentityRevIN()
    model.load_state_dict(fixture['model'])
    assert all(finite(p) for p in model.parameters()), 'Nonfinite parameters precede replay'
    model.train(fixture['training'])
    x = fixture['input'].cuda()
    rows = []
    for repaired in (False, True):
        if repaired:
            install_stable_mask(model.mask_generator)
        torch.set_rng_state(fixture['rng']['cpu'])
        torch.cuda.set_rng_state_all(fixture['rng']['cuda'])
        observed = {}
        def inspect_mask(module, inputs, output):
            logits = module.generator[0](inputs[0])
            observed.update(input_finite=finite(inputs[0]), mask_finite=finite(output),
                            max_logit=logits.detach().max().item(),
                            saturated_one=int((torch.sigmoid(logits.detach())==1).sum()))
        handle = model.mask_generator.register_forward_hook(inspect_mask)
        with torch.set_grad_enabled(repaired):
            prediction, frequency, contrastive = model(x)
            rec = torch.nn.functional.mse_loss(prediction, x)
            aux = frequency_loss(config)(frequency, model.revin_layer(x, 'transform'))
            loss = rec + config.dc_lambda * contrastive + config.auxi_lambda * aux
        handle.remove()
        row = {'variant': 'stable' if repaired else 'original', 'mask': observed,
               'outputs_finite': [finite(v) for v in (prediction,frequency,contrastive)],
               'loss_finite': finite(loss)}
        if repaired:
            assert row['loss_finite'] and all(row['outputs_finite']) and observed['mask_finite'], row
            loss.backward()
            bad = [n for n,p in model.named_parameters() if p.grad is not None and not finite(p.grad)]
            row.update(loss=float(loss.detach()), nonfinite_gradient_parameters=bad)
            assert not bad, bad
        else:
            assert not observed['mask_finite'], 'Full captured failure did not reproduce'
        rows.append(row)
        del prediction, frequency, contrastive, rec, aux, loss
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--component-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    mode = 'component' if args.component_only else 'full'
    destination = benchmark.ROOT/'results/swat'/f'captured-mask-replay-{mode}'
    destination.mkdir(exist_ok=False)
    benchmark.write_json(destination/'status.json', {'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    source = benchmark.ROOT/'results/swat/full/catch-score-norevin-diagnostic-v2-2021'
    provenance = read_provenance()
    device = 'cpu' if args.component_only else 'cuda'
    result = {'source':str(source), 'mode':mode, 'job_id':os.environ.get('SLURM_JOB_ID'),
              'torch':torch.__version__, 'upstream_commit':provenance['commit'],
              'fixture_sha256':benchmark.sha256(source/'mask_failure.pt'),
              'component':component_check(source,device)}
    if not args.component_only:
        result['full'] = full_check(source)
        result['gpu'] = torch.cuda.get_device_name(0)
    result['limitation'] = 'One captured no-RevIN failure. Full-training stability and window4096 cause remain unverified.'
    benchmark.write_json(destination/'result.json',result)
    for path in (Path(__file__), Path(__file__).parents[1]/'stable_mask.py'):
        (destination/path.name).write_text(path.read_text())
    benchmark.write_json(destination/'status.json', {'status':'COMPLETED'})
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
