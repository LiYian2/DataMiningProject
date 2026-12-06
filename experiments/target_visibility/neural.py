"""Matched target-view CATCH adapters: only selected-target visibility differs.

Each window supplies four views. Both arms use fixed normal-fit statistics for
that view's selected target and native per-window statistics for other channels.
The hidden arm replaces its target before any statistic or FFT is computed.
Original target values enter the training reference and anomaly residual only.
"""
import hashlib
import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from support import CONFIG, ROOT

N = CONFIG['neural']
sys.path.insert(0, str(ROOT / '.cache/extension-a-deps'))
_base = ROOT / 'CATCH/ts_benchmark'
for _name, _path in [('ts_benchmark', _base),
                     ('ts_benchmark.baselines', _base / 'baselines'),
                     ('ts_benchmark.baselines.catch', _base / 'baselines/catch')]:
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        _module.__path__ = [str(_path)]
        sys.modules[_name] = _module
CATCHModel = importlib.import_module(
    'ts_benchmark.baselines.catch.models.CATCH_model').CATCHModel


def fit_statistics_from(fit):
    """Caller supplies normal fit records only; no held-out adaptation occurs."""
    values = np.asarray(fit, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (128, 4):
        raise ValueError('fit records must have shape [N,128,4]')
    if not np.isfinite(values).all():
        raise ValueError('non-finite fit input')
    return {
        'mean': values.mean(axis=(0, 1), dtype=np.float32).tolist(),
        'stdev': np.sqrt(values.var(axis=(0, 1), dtype=np.float32) + np.float32(1e-5)).tolist(),
        'windows': len(values), 'origin': 'normal_fit_only', 'eps': 1e-5,
    }


def strict_forward(self, x, attn_mask=None):
    batch, count, _ = x.shape

    def project(layer):
        return layer(x).reshape(batch, count, self.heads, self.dim_head).transpose(1, 2)

    q, k, v = [project(layer) for layer in (self.to_q, self.to_k, self.to_v)]
    dots = q @ k.transpose(-1, -2)
    norm = torch.norm(q, dim=-1, keepdim=True) @ torch.norm(k, dim=-1, keepdim=True).transpose(-1, -2)
    dc = self.dynamicalContranstiveLoss(dots, attn_mask, norm)
    masked = (dots * attn_mask[:, None]).masked_fill(attn_mask[:, None] == 0, -torch.inf)
    attention = (masked / self.d_k).softmax(-1)
    self.last_blocked_mass = float((attention * (1 - attn_mask[:, None])).abs().max().detach())
    output = (attention @ v).transpose(1, 2).reshape(batch, count, -1)
    return self.to_out(output), attention, dc


class TargetVisibilityAdapter(nn.Module):
    def __init__(self, core, arm, fit_statistics, normalization_mode='fixed'):
        super().__init__()
        if arm not in ('visible_fixed', 'hidden_fixed'):
            raise ValueError(arm)
        if normalization_mode not in ('fixed', 'own'):
            raise ValueError(normalization_mode)
        if normalization_mode == 'own' and arm != 'visible_fixed':
            raise ValueError('own statistics is a visible-only fixture bridge')
        self.core = core
        self.arm = arm
        self.normalization_mode = normalization_mode
        self.register_buffer('fit_mean', torch.tensor(fit_statistics['mean'], dtype=torch.float32))
        self.register_buffer('fit_stdev', torch.tensor(fit_statistics['stdev'], dtype=torch.float32))
        if self.fit_mean.shape != (4,) or self.fit_stdev.shape != (4,):
            raise ValueError('expected four fit-statistic values')
        if not torch.isfinite(self.fit_mean).all() or not torch.isfinite(self.fit_stdev).all() or not (self.fit_stdev > 0).all():
            raise ValueError('invalid fit statistics')
        graph = torch.eye(4)
        graph[0, 1] = graph[1, 0] = 1
        self.register_buffer('oracle_graph', graph)
        self._selected_target = None
        layer = core.revin_layer
        if layer.affine or layer.subtract_last:
            raise ValueError('requires non-affine, mean-centered RevIN')
        original_forward = layer.forward
        owner = self

        def controlled_revin(layer, x, mode):
            if mode == 'norm':
                index = owner._selected_target
                if index is None or len(index) != len(x):
                    raise RuntimeError('one selected target per input view is required')
                index = index.to(x.device)
                rows = torch.arange(len(x), device=x.device)
                safe_input = x
                if owner.arm == 'hidden_fixed':
                    target_mask = torch.arange(x.shape[-1], device=x.device)[None, None, :] == index[:, None, None]
                    safe_input = torch.where(target_mask, owner.fit_mean[None, None, :], x)
                # No target-dependent statistic is retained in either fixed arm.
                layer._get_statistics(safe_input)
                if owner.normalization_mode == 'fixed':
                    layer.mean = layer.mean.clone()
                    layer.stdev = layer.stdev.clone()
                    layer.mean[rows, 0, index] = owner.fit_mean[index]
                    layer.stdev[rows, 0, index] = owner.fit_stdev[index]
                return layer._normalize(safe_input)
            return original_forward(x, mode)

        layer.forward = types.MethodType(controlled_revin, layer)
        generator = core.mask_generator

        def fixed_mask(generator, x):
            probabilities = generator.generator(x)
            # Keep the same RNG-consumption shape/order in both arms.
            generator._bernoulli_gumbel_rsample(probabilities)
            mask = owner.oracle_graph.unsqueeze(0).expand(len(x), -1, -1)
            generator.last_mask = mask.detach().reshape(-1, 8, 4, 4)
            return mask

        generator.forward = types.MethodType(fixed_mask, generator)
        for attention, _ in core.frequency_transformer.transformer.layers:
            attention.fn.forward = types.MethodType(strict_forward, attention.fn)

    def forward_views(self, x, selected_target):
        """Full outputs for one selected-target choice per row (fixture/audit API)."""
        if x.ndim != 3 or x.shape[1:] != (128, 4):
            raise ValueError('expected [batch,128,4] input')
        selected = torch.as_tensor(selected_target, device=x.device, dtype=torch.long)
        if selected.shape != (len(x),) or bool(((selected < 0) | (selected >= 4)).any()):
            raise ValueError('invalid selected target indices')
        self._selected_target = selected
        return self.core(x)

    def forward_view(self, x, target):
        return self.forward_views(x, torch.full((len(x),), target, device=x.device, dtype=torch.long))

    def forward(self, x):
        batch, length, channels = x.shape
        if (length, channels) != (128, 4):
            raise ValueError('expected [batch,128,4] input')
        views = x[:, None].expand(-1, channels, -1, -1).reshape(batch * channels, length, channels)
        selected = torch.arange(channels, device=x.device).repeat(batch)
        output, spectrum, dc = self.forward_views(views, selected)
        select = torch.arange(channels, device=x.device).reshape(1, channels, 1, 1).expand(batch, channels, length, 1)

        def diagonal(values):
            return values.reshape(batch, channels, length, channels).gather(3, select).squeeze(-1).permute(0, 2, 1).contiguous()

        return diagonal(output), diagonal(spectrum), dc

    def target_reference_transform(self, x):
        if self.normalization_mode != 'fixed':
            raise ValueError('training is defined only for the two fixed-statistic arms')
        return (x - self.fit_mean[None, None]) / self.fit_stdev[None, None]


def build(arm, seed, fit_statistics, device=None, normalization_mode='fixed'):
    torch.manual_seed(seed)
    backbone = N.get('backbone') or N['backbones']['small']
    core = CATCHModel(SimpleNamespace(**backbone)).cpu()
    adapter = TargetVisibilityAdapter(core, arm, fit_statistics, normalization_mode)
    return adapter.to(device or CONFIG['device'])


def losses(model, x, output, spectrum, dc):
    mse = (output - x).square().mean()
    target_spectrum = torch.fft.fft(model.target_reference_transform(x), dim=1)
    frequency = (spectrum - target_spectrum).abs().mean()
    return mse + N['auxi_lambda'] * frequency + N['dc_lambda'] * dc, mse, frequency


def per_channel_scores(x, prediction):
    error = (np.asarray(x) - np.asarray(prediction)).astype(float)
    time = np.square(error).mean(1)
    patches = np.lib.stride_tricks.sliding_window_view(error, 32, axis=1)[:, ::16]
    local = np.abs(np.fft.fft(patches, axis=-1)).mean(-1)
    accum = np.zeros((len(error), 128, 4)); counts = np.zeros(128)
    for i in range(local.shape[1]):
        accum[:, i * 16:i * 16 + 32] += local[:, i, None, :]
        counts[i * 16:i * 16 + 32] += 1
    frequency = (accum / counts[None, :, None]).mean(1)
    return {'time': time, 'frequency': frequency, 'joint': time + N['score_lambda'] * frequency}


def scores(x, prediction):
    # Keep the original arithmetic/reduction order for the all-channel primary.
    error = x - prediction
    time = np.square(error.astype(float)).mean((1, 2))
    patches = np.lib.stride_tricks.sliding_window_view(error.astype(float), 32, axis=1)[:, ::16]
    local = np.abs(np.fft.fft(patches, axis=-1)).mean((2, 3))
    accum = np.zeros((len(x), 128)); counts = np.zeros(128)
    for i in range(local.shape[1]):
        accum[:, i * 16:i * 16 + 32] += local[:, i, None]
        counts[i * 16:i * 16 + 32] += 1
    frequency = (accum / counts).mean(1)
    return dict(time=time, frequency=frequency, joint=time + N['score_lambda'] * frequency)


def predict(model, x, seed):
    model.eval(); predictions = []
    with torch.inference_mode():
        for start in range(0, len(x), N['inference_batch_size']):
            torch.manual_seed(seed + start)
            values = torch.from_numpy(x[start:start + N['inference_batch_size']]).to(next(model.parameters()).device)
            output, frequency, dc = model(values)
            assert all(torch.isfinite(v).all() for v in (output, frequency, dc))
            predictions.append(output.cpu().numpy())
    prediction = np.concatenate(predictions)
    return prediction, scores(x, prediction)


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
