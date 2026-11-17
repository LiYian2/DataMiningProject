"""CATCH study model with exact R3 surrogate and paired randomness.

Active reconstruction follows CATCH 3647c69: full FFT, channel transformer,
residual flatten heads, inverse FFT, ircom. Unused released layers are omitted.
The released non-individual head does not apply head_dropout; retain and report
that effective behavior rather than silently introducing another intervention.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CANONICAL_CHANNELS = 32


def stable_seed(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**63 - 1)


def paired_gumbels(training_seed, identities: Sequence[tuple[str, int]], targets,
                   draw, *, stream="inference", device="cpu", channel_ids=None):
    """One pair per canonical node pair, subsequently broadcast across patches.

    First29 slots identify common fields; last3 pair added controller/copy slots.
    Cell, cadence, ordering and batch size never enter a sample's seed.
    """
    if len(identities) != len(targets):
        raise ValueError("one target identity is required per window")
    samples = []
    for (record, timestamp), target in zip(identities, targets):
        rng = np.random.default_rng(stable_seed(training_seed, str(record),
                                              int(timestamp), int(target), int(draw), stream))
        uniform = rng.random((32, 32, 2))
        uniform = np.clip(uniform, np.finfo(np.float64).tiny, 1 - np.finfo(np.float64).eps)
        samples.append((-np.log(-np.log(uniform))).astype(np.float32))
    value = torch.from_numpy(np.stack(samples)).to(device=device)
    if channel_ids is not None:
        index = torch.as_tensor(channel_ids, dtype=torch.long, device=device)
        value = value.index_select(1, index).index_select(2, index)
    return value


@dataclass(frozen=True)
class ModelConfig:
    seq_len: int = 256
    n_vars: int = 29
    mask_mode: str = "frequency"
    access: str = "ordinary"
    target_count: int = 15
    d_model: int = 16
    cf_dim: int = 32
    d_ff: int = 64
    e_layers: int = 2
    n_heads: int = 2
    head_dim: int = 16
    dropout: float = 0.2
    head_dropout: float = 0.1
    regular_lambda: float = 0.5
    temperature: float = 0.07
    revin_eps: float = 1e-5
    channel_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.seq_len < 32 or self.seq_len % 32:
            raise ValueError("length must be a positive multiple of 32")
        if not 1 < self.n_vars <= 32 or not 1 <= self.target_count <= self.n_vars:
            raise ValueError("invalid input width or target count")
        if self.mask_mode not in ("frequency", "shared"):
            raise ValueError("mask_mode must be frequency or shared")
        if self.access not in ("ordinary", "visible", "hidden"):
            raise ValueError("invalid target access mode")
        if not 0 <= self.dropout < 1 or self.temperature <= 0:
            raise ValueError("invalid dropout or temperature")
        ids = tuple(self.channel_ids) or tuple(range(self.n_vars))
        if len(ids) != self.n_vars or len(set(ids)) != len(ids) or not all(0 <= i < 32 for i in ids):
            raise ValueError("channel_ids must identify unique canonical positions")
        object.__setattr__(self, "channel_ids", ids)

    @property
    def patch_size(self):
        return self.seq_len // 16

    @property
    def patch_stride(self):
        return self.seq_len // 32

    @property
    def patch_count(self):
        return (self.seq_len - self.patch_size) // self.patch_stride + 1

    def receipt(self):
        return {**asdict(self), "patch_size": self.patch_size, "patch_stride": self.patch_stride,
                "patch_count": self.patch_count, "individual": 0, "affine": 0,
                "subtract_last": 0, "frequency_training_weight": 0,
                "head_dropout_effective": 0,
                "omitted_unused_released_modules": ["norm", "rfftlayer", "final"],
                "sampler_keep_probability": "sigmoid(2*logit)",
                "strict_gate": "softmax(scores/sqrt(head_dim))*M_ST; normalize each row",
                "diagonal": "fixed one with zero logit gradient",
                "gumbel_coupling": "same canonical node-pair noise across all patches"}


def paired_dropout(x, p, training, seed, name, channel_ids):
    """Pair common fields even across B29/32; feature/channel axis is explicit."""
    if not training or p == 0:
        return x
    if seed is None:
        raise ValueError("training requires an explicit dropout seed")
    shape = list(x.shape)
    shape[-2] = 32
    generator = torch.Generator(device=x.device).manual_seed(stable_seed(seed, name))
    keep = torch.rand(shape, generator=generator, device=x.device) >= p
    index = torch.as_tensor(channel_ids, device=x.device, dtype=torch.long)
    return x * keep.index_select(-2, index).to(x.dtype) / (1 - p)


def strict_attention(scores, mask):
    """Softmax first, multiply M_ST, renormalize. No detached hard exclusion."""
    weights = scores.softmax(dim=-1) * mask.unsqueeze(-3)
    return weights / weights.sum(dim=-1, keepdim=True)


def dynamical_contrastive_loss(scores, query, key, mask, temperature, regular_lambda):
    # Released zero-norm cosine is undefined. Clamp only the norm denominator
    # at1e-12; finite nondegenerate cases retain the released cosine ratio.
    norm = query.norm(dim=-1, keepdim=True) * key.norm(dim=-1).unsqueeze(-2)
    cosine = (scores / norm.clamp_min(1e-12)).mean(dim=-3)
    scaled = cosine / temperature
    weights = (scaled - scaled.amax(dim=-1, keepdim=True)).exp()
    cluster = -((weights * mask).sum(-1) / weights.sum(-1)).log().mean(-1)
    count = mask.shape[-1]
    eye = torch.eye(count, device=mask.device, dtype=mask.dtype)
    # Preserve released L1 derivative: closed edges have zero regularizer grad.
    # Replacing abs(M-I) by the forward-equal off-diagonal sum changes backward.
    regular = (mask - eye).abs().sum(dim=(-2, -1)) / (count * (count - 1))
    return (cluster + regular_lambda * regular).mean()


class ChannelMask(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.generator = nn.Linear(2 * cfg.patch_size, cfg.n_vars, bias=False)
        nn.init.zeros_(self.generator.weight)

    def forward(self, patches, gumbel_noise, override=None):
        raw_logits = self.generator(patches)
        logits = raw_logits
        if self.cfg.mask_mode == "shared":
            logits = raw_logits.mean(1, keepdim=True).expand_as(raw_logits)
        if gumbel_noise.shape != (patches.shape[0], self.cfg.n_vars, self.cfg.n_vars, 2):
            raise ValueError("Gumbels must have shape [batch, channel, channel, 2]")
        paired = torch.stack((logits, -logits), -1) + gumbel_noise[:, None]
        soft = paired.softmax(-1)[..., 0]
        hard = (paired.argmax(-1) == 0).to(soft.dtype)
        mask = hard + (soft - soft.detach())
        eye = torch.eye(self.cfg.n_vars, dtype=torch.bool, device=patches.device)
        mask = mask.masked_fill(eye, 1)
        if override is not None:
            mask = torch.as_tensor(override, device=patches.device, dtype=patches.dtype).expand_as(mask)
            if not bool((mask.diagonal(dim1=-2, dim2=-1) == 1).all()):
                raise ValueError("diagnostic mask must retain all self edges")
        return mask, raw_logits, logits


class ChannelBlock(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.cfg, self.index = cfg, index
        self.attention_norm = nn.LayerNorm(cfg.cf_dim)
        self.ff_norm = nn.LayerNorm(cfg.cf_dim)
        self.to_q = nn.Linear(cfg.cf_dim, cfg.n_heads * cfg.head_dim)
        self.to_k = nn.Linear(cfg.cf_dim, cfg.n_heads * cfg.head_dim)
        self.to_v = nn.Linear(cfg.cf_dim, cfg.n_heads * cfg.head_dim)
        self.to_out = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.cf_dim)
        self.ff1 = nn.Linear(cfg.cf_dim, cfg.d_ff)
        self.ff2 = nn.Linear(cfg.d_ff, cfg.cf_dim)

    def drop(self, x, seed, name):
        return paired_dropout(x, self.cfg.dropout, self.training, seed,
                              f"block{self.index}.{name}", self.cfg.channel_ids)

    def forward(self, x, mask, dropout_seed):
        cfg = self.cfg
        normalized = self.attention_norm(x)
        shape = (*normalized.shape[:-1], cfg.n_heads, cfg.head_dim)
        q, k, v = [layer(normalized).reshape(shape).transpose(-3, -2)
                   for layer in (self.to_q, self.to_k, self.to_v)]
        scores = q @ k.transpose(-1, -2)
        attention = strict_attention(scores / math.sqrt(cfg.head_dim), mask)
        dcl = dynamical_contrastive_loss(scores, q, k, mask, cfg.temperature, cfg.regular_lambda)
        out = (attention @ v).transpose(-3, -2).flatten(-2)
        x = x + self.drop(self.to_out(out), dropout_seed, "attention")
        hidden = self.drop(F.gelu(self.ff1(self.ff_norm(x))), dropout_seed, "ff1")
        return x + self.drop(self.ff2(hidden), dropout_seed, "ff2"), dcl, attention


class FlattenHead(nn.Module):
    def __init__(self, width, length):
        super().__init__()
        self.residual = nn.ModuleList([nn.Linear(width, width) for _ in range(3)])
        self.output = nn.Linear(width, length)

    def forward(self, x):
        x = x.flatten(-2)
        for layer in self.residual:
            x = x + F.relu(layer(x))
        return self.output(x)


@dataclass
class StudyOutput:
    prediction: torch.Tensor
    frequency: torch.Tensor
    dcl: torch.Tensor
    mask: torch.Tensor
    raw_logits: torch.Tensor
    logits: torch.Tensor
    patches: torch.Tensor
    attention: tuple[torch.Tensor, ...]
    mean: torch.Tensor
    stdev: torch.Tensor


class StudyCATCH(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mask_generator = ChannelMask(config)
        self.patch_embedding = nn.Linear(2 * config.patch_size, config.cf_dim)
        self.blocks = nn.ModuleList([ChannelBlock(config, i) for i in range(config.e_layers)])
        self.projection = nn.Linear(config.cf_dim, config.d_model * 2)
        self.get_r = nn.Linear(config.d_model * 2, config.d_model * 2)
        self.get_i = nn.Linear(config.d_model * 2, config.d_model * 2)
        width = config.d_model * 2 * config.patch_count
        self.head_real = FlattenHead(width, config.seq_len)
        self.head_imag = FlattenHead(width, config.seq_len)
        self.ircom = nn.Linear(config.seq_len * 2, config.seq_len)

    def normalize(self, x, targets):
        cfg = self.config
        if x.ndim != 3 or x.shape[1:] != (cfg.seq_len, cfg.n_vars):
            raise ValueError("input shape differs from model configuration")
        selected = None
        if cfg.access != "ordinary":
            if targets is None:
                raise ValueError("access views require one selected target per sample")
            selected = torch.as_tensor(targets, dtype=torch.long, device=x.device)
            if selected.shape != (len(x),) or not bool(((selected >= 0) & (selected < cfg.target_count)).all()):
                raise ValueError("invalid selected targets")
        elif targets is not None:
            raise ValueError("ordinary reconstruction does not select one target")
        rows = torch.arange(len(x), device=x.device)
        if cfg.access == "hidden":
            x = x.clone()
            x[rows, :, selected] = 0  # BEFORE every statistic and FFT path.
        mean = x.mean(1, keepdim=True).detach()
        stdev = (x.var(1, keepdim=True, unbiased=False) + cfg.revin_eps).sqrt().detach()
        if selected is not None:
            mean, stdev = mean.clone(), stdev.clone()
            mean[rows, 0, selected], stdev[rows, 0, selected] = 0, 1
        return (x - mean) / stdev, mean, stdev

    def forward(self, x, *, gumbel_noise, targets=None, dropout_seed=None, mask_override=None):
        cfg = self.config
        x, mean, stdev = self.normalize(x, targets)
        spectrum = torch.fft.fft(x.transpose(1, 2))
        real = spectrum.real.unfold(-1, cfg.patch_size, cfg.patch_stride).transpose(1, 2)
        imag = spectrum.imag.unfold(-1, cfg.patch_size, cfg.patch_stride).transpose(1, 2)
        patches = torch.cat((real, imag), -1)
        mask, raw_logits, logits = self.mask_generator(patches, gumbel_noise, mask_override)
        z = paired_dropout(self.patch_embedding(patches), cfg.dropout, self.training,
                           dropout_seed, "patch_embedding", cfg.channel_ids)
        losses, attentions = [], []
        for block in self.blocks:
            z, loss, attention = block(z, mask, dropout_seed)
            losses.append(loss)
            attentions.append(attention)
        z = paired_dropout(z, cfg.dropout, self.training, dropout_seed, "projection", cfg.channel_ids)
        z = self.projection(z)
        real = self.head_real(self.get_r(z).transpose(1, 2))
        imag = self.head_imag(self.get_i(z).transpose(1, 2))
        frequency = torch.complex(real, imag)
        time = torch.fft.ifft(frequency)
        reconstructed = self.ircom(torch.cat((time.real, time.imag), -1)).transpose(1, 2)
        return StudyOutput(reconstructed * stdev + mean, frequency.transpose(1, 2),
                           torch.stack(losses).mean(), mask, raw_logits, logits, patches,
                           tuple(attentions), mean, stdev)


def initialize_model(config, seed, device="cpu"):
    """Per-module seeds make shared tensors identical across channel widths."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = StudyCATCH(config)
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                generator = torch.Generator().manual_seed(stable_seed(seed, "parameter", name))
                bound = 1 / math.sqrt(module.in_features)
                with torch.no_grad():
                    module.weight.uniform_(-bound, bound, generator=generator)
                    if module.bias is not None:
                        module.bias.uniform_(-bound, bound, generator=generator)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(model.mask_generator.generator.weight)
    return model.to(device)


def reconstruction_loss(output, truth, targets=None, target_count=15):
    if targets is None:
        return (output.prediction[:, :, :target_count] - truth[:, :, :target_count]).square().mean()
    rows = torch.arange(len(truth), device=truth.device)
    return (output.prediction[rows, :, targets] - truth[rows, :, targets]).square().mean()


def make_optimizer(model):
    mask = list(model.mask_generator.parameters())
    mask_ids = {id(p) for p in mask}
    backbone = [p for p in model.parameters() if id(p) not in mask_ids]
    assert mask_ids.isdisjoint({id(p) for p in backbone})
    assert len(mask) + len(backbone) == len(list(model.parameters()))
    return torch.optim.Adam([{"params": backbone, "lr": 1e-4, "name": "backbone"},
                             {"params": mask, "lr": 1e-5, "name": "mask"}])


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def mask_statistics(output):
    mask = output.mask.detach()
    c = mask.shape[-1]
    off = ~torch.eye(c, dtype=torch.bool, device=mask.device)
    degree = mask.sum(-1)
    blocked = max(float(a.detach().masked_select((mask == 0).unsqueeze(-3)).abs().max())
                  if bool((mask == 0).any()) else 0.0 for a in output.attention)
    return {"off_diagonal_density": float(mask[..., off].mean()),
            "row_degree_min": float(degree.min()), "row_degree_mean": float(degree.mean()),
            "row_degree_max": float(degree.max()),
            "across_patch_mask_std": float(mask[..., off].std(1, correction=0).mean()),
            "blocked_attention_max": blocked,
            "attention_row_sum_error": max(float((a.detach().sum(-1) - 1).abs().max()) for a in output.attention)}


def gradient_audit(model, output, mse, targets=None):
    """Separate MSE/DCL logit gradients, including closed/self/hidden rows."""
    mask = output.mask.detach()
    diagonal = torch.eye(mask.shape[-1], device=mask.device, dtype=torch.bool).expand_as(mask)
    groups = {"open": (mask == 1) & ~diagonal, "closed": mask == 0, "self": diagonal}
    hidden_rows = None
    if model.config.access == "hidden":
        hidden_rows = torch.zeros_like(mask, dtype=torch.bool)
        rows = torch.arange(len(mask), device=mask.device)
        hidden_rows[rows, :, targets, :] = True
        groups["hidden_query"] = hidden_rows & ~diagonal
    result = {}
    for name, loss in (("MSE", mse), ("DCL", output.dcl)):
        logits_grad, weight_grad = torch.autograd.grad(
            loss, (output.raw_logits, model.mask_generator.generator.weight),
            retain_graph=True, allow_unused=True)
        if logits_grad is None or weight_grad is None:
            raise AssertionError(f"{name} is disconnected from mask generator")
        row = {"generator_gradient_norm": float(weight_grad.norm()),
               "finite": bool(torch.isfinite(logits_grad).all() and torch.isfinite(weight_grad).all())}
        for group, select in groups.items():
            value = logits_grad[select]
            row[group] = {"n": int(value.numel()), "norm": float(value.norm()),
                          "max_abs": float(value.abs().max()) if value.numel() else 0.0}
        if hidden_rows is not None:
            contribution = torch.einsum("bpij,bpik->jk", logits_grad * hidden_rows, output.patches)
            row["hidden_query_weight_contribution_norm"] = float(contribution.norm())
        result[name] = row
    if hidden_rows is not None:
        result["hidden_query_logit_max_abs"] = float(output.raw_logits.detach()[hidden_rows].abs().max())
        result["hidden_query_keep_probability_max_error"] = float(
            ((2 * output.logits.detach()[hidden_rows]).sigmoid() - 0.5).abs().max())
    return result
