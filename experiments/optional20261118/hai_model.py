"""Small interventions on the frozen study network, scoped to one worker process."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from unittest.mock import patch
import math

import numpy as np
import torch

from experiments.redesign20261118 import model as core, inference

@dataclass(frozen=True)
class WideConfig(core.ModelConfig):
    def __post_init__(self):
        assert self.n_vars == 36 and self.seq_len == 256 and self.access == "ordinary"
        assert self.mask_mode in ("frequency","shared")
        object.__setattr__(self, "channel_ids", tuple(range(36)))


def extend_dropout(x, p, training, seed, name, channel_ids):
    if not training or not p:
        return x
    # Preserve original canonical slots; new fields use an independent stream.
    def part(width, stream):
        shape = list(x.shape)
        shape[-2] = width
        g = torch.Generator(device=x.device).manual_seed(core.stable_seed(seed, "dropout", stream))
        return torch.rand(shape, generator=g, device=x.device) >= p
    return x * torch.cat((part(32,name), part(4,name+".extra")), -2).to(x.dtype)/(1-p)


def optional_sampler(kind, width):
    base_sampler = core.paired_gumbels
    def sample(seed, identities, targets, draw, *, stream="inference", device="cpu", channel_ids=None):
        if kind == "released":
            # Generate each example independently, preserving inference invariance to batching.
            noises = []
            for (record,time), target in zip(identities,targets):
                g = torch.Generator(device=device).manual_seed(core.stable_seed(seed,record,int(time),int(target),int(draw),stream,"independent-patches"))
                noises.append(torch.empty((31,width,width,2),device=device).exponential_(generator=g).log_().neg_())
            return torch.stack(noises)
        noise = base_sampler(seed,identities,targets,draw,stream=stream,device=device,channel_ids=tuple(range(min(width,32))))
        if width <= 32:
            return noise
        parts=[]
        for (record,time), target in zip(identities,targets):
            rng=np.random.default_rng(core.stable_seed(seed,record,int(time),int(target),int(draw),stream,"wide"))
            parts.append(rng.gumbel(size=(width,width,2)).astype(np.float32))
        result = torch.tensor(np.stack(parts),device=device)
        result[:,:32,:32] = noise
        return result
    return sample


def released_attention(scaled, mask):
    # Original c_Attention scales after multiplying by M and adding the finite bias.
    return (scaled * mask.unsqueeze(-3) + torch.where(mask==0,-math.log(1e10)/4,0.).unsqueeze(-3)).softmax(-1)


def released_mask(self, patches, noise, override=None):
    assert override is None
    raw = self.generator(patches)
    soft = (torch.stack((raw,-raw),-1)+noise).softmax(-1)
    keep = (soft.argmax(-1)==0).to(raw.dtype)+(soft[...,0]-soft[...,0].detach())
    eye = torch.eye(raw.shape[-1],device=raw.device,dtype=torch.bool)
    return keep.masked_fill(eye,1),raw,raw


def identity_norm(self, x, targets):
    assert targets is None
    return x, torch.zeros_like(x[:,:1]), torch.ones_like(x[:,:1])


@contextmanager
def operators(kind, width):
    sampler=optional_sampler(kind,width)
    with ExitStack() as stack:
        stack.enter_context(patch.object(inference, "paired_gumbels",sampler))
        if width>32:
            stack.enter_context(patch.object(core,"paired_dropout",extend_dropout))
        if kind=="revin_off":
            stack.enter_context(patch.object(core.StudyCATCH,"normalize",identity_norm))
        if kind=="released":
            stack.enter_context(patch.object(core,"strict_attention",released_attention))
            stack.enter_context(patch.object(core.ChannelMask,"forward",released_mask))
        if kind in ("ci","cd"):
            def fixed_mask(self, patches, noise, override=None):
                size=patches.shape[-2]
                base=torch.eye(size,device=patches.device) if kind=="ci" else torch.ones((size,size),device=patches.device)
                value=base.expand(*patches.shape[:2],size,size)
                return value,value,value
            stack.enter_context(patch.object(core.ChannelMask,"forward",fixed_mask))
            stack.enter_context(patch.object(core,"dynamical_contrastive_loss",lambda scores,*args: scores.new_zeros(())))
        yield sampler


def network(kind, view, mask, seed, width, device):
    cfg=(WideConfig if width>32 else core.ModelConfig)(seq_len=256,n_vars=width,mask_mode=mask)
    return core.initialize_model(cfg,seed,device)
