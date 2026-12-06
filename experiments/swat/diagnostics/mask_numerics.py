"""Reproduce a numerical hazard in the real mask generator, not a training verdict.

Finite linear activations can round sigmoid probabilities to exactly 0 or 1.
The upstream log-odds conversion then feeds infinities to Gumbel softmax.
A direct-logit expression is algebraically equivalent away from rounding, but
is only a candidate repair until the first non-finite full-training operation
has been captured. No benchmark model is modified by this diagnostic.
"""
import json
from pathlib import Path
import sys
import torch
from torch.nn.functional import gumbel_softmax

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'CATCH'))
from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator

torch.set_num_threads(4)
model = channel_mask_generator(input_size=256,n_vars=51)
with torch.no_grad():
    model.generator[0].weight.zero_()
    model.generator[0].weight[:,0] = 1
rows = []
for magnitude in (0.,1.,5.,10.,16.,20.,-20.,100.):
    x = torch.zeros(1,51,512)
    x[:,:,0] = magnitude
    x.requires_grad_()
    torch.manual_seed(2021)
    out = model(x)
    out.sum().backward()
    rows.append({'linear_activation':magnitude,'sigmoid':torch.sigmoid(torch.tensor(magnitude)).item(),
                 'mask_finite':bool(torch.isfinite(out).all()),
                 'input_gradient_finite':bool(torch.isfinite(x.grad).all())})
assert not next(r for r in rows if r['linear_activation']==20.)['mask_finite']
# Compare the candidate formula to actual upstream sampling on moderate logits.
checks = []
for magnitude in (0.,1.,5.,20.,100.):
    logits = torch.full((1,51,51),magnitude,requires_grad=True)
    probability = torch.sigmoid(logits)
    torch.manual_seed(2021)
    original = model._bernoulli_gumbel_rsample(probability)
    torch.manual_seed(2021)
    stable = gumbel_softmax(torch.stack((logits,-logits),dim=-1).reshape(-1,2),hard=True)[:,0].reshape_as(logits)
    weights = torch.linspace(.1,1.,stable.numel()).reshape_as(stable)
    stable_grad = torch.autograd.grad((stable*weights).sum(),logits,retain_graph=True)[0]
    result = {'activation':magnitude,'stable_mask_finite':bool(torch.isfinite(stable).all()),
              'stable_gradient_finite':bool(torch.isfinite(stable_grad).all()),
              'upstream_finite':bool(torch.isfinite(original).all())}
    if result['upstream_finite']:
        original_grad = torch.autograd.grad((original*weights).sum(),logits)[0]
        result['hard_mask_equal'] = bool(torch.equal(original,stable))
        result['max_gradient_difference'] = (stable_grad-original_grad).abs().max().item()
    assert result['stable_mask_finite'] and result['stable_gradient_finite']
    checks.append(result)
result = {'upstream_stress_test':rows,'candidate_formula_check':checks,
          'conclusion':'Real upstream component fails for finite saturated inputs. Full training root cause remains unconfirmed.'}
out = ROOT/'results/swat/mask-numerics'
out.mkdir(exist_ok=False)
(out/'diagnostic.py').write_text(Path(__file__).read_text())
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
