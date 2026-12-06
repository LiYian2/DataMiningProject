"""Import the pinned upstream CATCH backbone without unrelated CLI dependencies.

All files in CATCH stay unchanged. The released arm retains its finite mask;
other arms enforce exact blocking and vary only the declared mask operation.
"""
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from data import CONFIG, truth_masks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'.cache/extension-a-deps'))
BASE = ROOT/'CATCH/ts_benchmark'
for name, folder in [('ts_benchmark', BASE), ('ts_benchmark.baselines', BASE/'baselines'),
                     ('ts_benchmark.baselines.catch', BASE/'baselines/catch')]:
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(folder)]
        sys.modules[name] = module
CATCHModel = importlib.import_module('ts_benchmark.baselines.catch.models.CATCH_model').CATCHModel


def strict_forward(self, x, attn_mask=None):
    batch, count, _ = x.shape
    def project(layer):
        return layer(x).reshape(batch, count, self.heads, self.dim_head).transpose(1, 2)
    q, k, v = [project(layer) for layer in (self.to_q, self.to_k, self.to_v)]
    scores = q @ k.transpose(-1, -2)
    norm = torch.norm(q, dim=-1, keepdim=True) @ torch.norm(k, dim=-1, keepdim=True).transpose(-1, -2)
    dc = self.dynamicalContranstiveLoss(scores, attn_mask, norm)
    masked = (scores*attn_mask[:, None]).masked_fill(attn_mask[:, None] == 0, -torch.inf)
    attention = (masked/self.d_k).softmax(-1)
    self.last_blocked_mass = float((attention*(1-attn_mask[:, None])).abs().max().detach())
    out = (attention @ v).transpose(1, 2).reshape(batch, count, -1)
    return self.to_out(out), attention, dc


def build(arm, seed):
    if arm not in CONFIG['arms']:
        raise ValueError(arm)
    torch.manual_seed(seed)
    model = CATCHModel(SimpleNamespace(**CONFIG['backbone'])).cpu()
    generator = model.mask_generator
    original_forward = generator.forward
    original_sample = generator._bernoulli_gumbel_rsample
    oracle = torch.from_numpy(truth_masks())
    patches = len(oracle)

    def mask_forward(self, x):
        probability = self.generator(x)
        batch = len(x)//patches
        self.last_probability = probability.detach().reshape(batch, patches, 8, 8)
        if arm == 'released':
            return original_forward(x)
        if arm == 'shared':
            probability = probability.reshape(batch, patches, 8, 8).mean(1, keepdim=True).expand(-1, patches, -1, -1).reshape_as(probability)
        # Every arm consumes the same number of Gumbel draws, including controls.
        sampled = original_sample(probability).reshape(batch, patches, 8, 8)
        if arm == 'shared':
            sampled = sampled[:, :1].expand(-1, patches, -1, -1)
        elif arm == 'independent':
            sampled = torch.eye(8).expand(batch, patches, -1, -1)
        elif arm == 'all_open':
            sampled = torch.ones_like(sampled)
        elif arm == 'oracle_mask':
            sampled = oracle.expand(batch, -1, -1, -1)
        eye = torch.eye(8)
        mask = sampled*(1-eye)+eye
        self.last_mask = mask.detach()
        return mask.reshape(-1, 8, 8)

    generator.forward = types.MethodType(mask_forward, generator)
    if arm != 'released':
        for layer, _ in model.frequency_transformer.transformer.layers:
            layer.fn.forward = types.MethodType(strict_forward, layer.fn)
    return model


def train_losses(model, x, output, spectrum, dc):
    time_loss = (output-x).square().mean()
    normalized = model.revin_layer(x, 'transform')
    frequency_loss = (spectrum-torch.fft.fft(normalized, dim=1)).abs().mean()
    total = time_loss+CONFIG['auxi_lambda']*frequency_loss+CONFIG['dc_lambda']*dc
    return total, time_loss, frequency_loss


def scores(x, prediction):
    error = x-prediction
    time_score = np.square(error.astype(np.float64)).mean((1, 2))
    patches = np.lib.stride_tricks.sliding_window_view(error.astype(np.float64), 32, axis=1)[:, ::16]
    local = np.abs(np.fft.fft(patches, axis=-1)).mean((2, 3))
    accum = np.zeros((len(x), CONFIG['length']))
    count = np.zeros(CONFIG['length'])
    for i in range(local.shape[1]):
        accum[:, i*16:i*16+32] += local[:, i, None]
        count[i*16:i*16+32] += 1
    assert (count > 0).all()
    freq_score = (accum/count).mean(1)
    return dict(time=time_score, frequency=freq_score, joint=time_score+CONFIG['score_lambda']*freq_score)


def predict(model, x, seed):
    model.eval()
    output, probability = [], []
    with torch.inference_mode():
        for start in range(0, len(x), CONFIG['inference_batch_size']):
            torch.manual_seed(seed+start)
            prediction, frequency, dc = model(torch.from_numpy(x[start:start+CONFIG['inference_batch_size']]))
            if not all(torch.isfinite(v).all() for v in (prediction, frequency, dc)):
                raise FloatingPointError('Nonfinite inference')
            output.append(prediction.numpy())
            probability.append(model.mask_generator.last_probability.numpy())
    prediction = np.concatenate(output)
    return prediction, scores(x, prediction), np.concatenate(probability)
