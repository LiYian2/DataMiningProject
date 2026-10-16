"""CATCH mask controls; the upstream reconstruction backbone is unchanged."""
from types import MethodType

import torch
from torch.nn.functional import gumbel_softmax

MODES = ['frequency', 'shared', 'independent', 'dependent']


def controlled_mask(self, x):
    logits = self.generator[0](x)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite pre-sampler mask logits')
    n, c, _ = logits.shape
    assert n % self.patch_count == 0
    b = n // self.patch_count
    if self.mode == 'shared':
        logits = logits.reshape(b, self.patch_count, c, c).mean(1, keepdim=True).expand(-1, self.patch_count, -1, -1).reshape(n, c, c)
    pair = torch.stack((logits, -logits), dim=-1).reshape(-1, 2)
    # Draw the same number of Gumbels even for the fixed-mask controls.
    mask = gumbel_softmax(pair, hard=True)[:, 0].reshape(n, c, c)
    diagonal = torch.eye(c, device=x.device)
    if self.mode == 'shared':
        mask = mask.reshape(b, self.patch_count, c, c)[:, :1].expand(-1, self.patch_count, -1, -1).reshape(n, c, c)
    elif self.mode == 'independent':
        mask = diagonal.expand(n, -1, -1)
    elif self.mode == 'dependent':
        mask = torch.ones_like(mask)
    mask = mask*(1-diagonal)+diagonal
    self.last_mask = mask.detach()
    return mask


def install_control(model, mode):
    assert mode in MODES
    module = model.mask_generator
    module.mode = mode
    module.patch_count = (model.seq_len-model.patch_size)//model.patch_stride+1
    module.forward = MethodType(controlled_mask, module)


def target_loss(output, target):
    return torch.square(output[:, :, :15]-target[:, :, :15]).mean()
