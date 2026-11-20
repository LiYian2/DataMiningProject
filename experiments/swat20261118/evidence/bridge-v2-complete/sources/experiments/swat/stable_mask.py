"""Numerically stable form of CATCH's existing two-class mask sampler.

Upstream uses [log(p/(1-p)), log((1-p)/p)] with p=sigmoid(a).
These equal [a, -a] algebraically, but the sigmoid round trip can saturate.
Keep the two logits (not [a, 0]), sampling temperature, hard mask and diagonal.
Bind this forward to an existing module to retain parameters and initialization RNG.
"""
from types import MethodType

import torch
from torch.nn.functional import gumbel_softmax


def stable_forward(self, x):
    logits = self.generator[0](x)
    pair = torch.stack((logits, -logits), dim=-1).reshape(-1, 2)
    mask = gumbel_softmax(pair, hard=True)[:, 0].reshape_as(logits)
    diagonal = torch.eye(self.n_vars, device=x.device)
    return torch.einsum('bcd,cd->bcd', mask, 1 - diagonal) + diagonal


def install_stable_mask(module):
    module.forward = MethodType(stable_forward, module)
