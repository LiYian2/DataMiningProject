"""Device-aware adapter derived from the frozen CPU follow-up; same model/losses."""
import importlib
import sys
import types
from types import SimpleNamespace
import numpy as np
import torch
from support import CONFIG, ROOT

N = CONFIG['neural']
sys.path.insert(0, str(ROOT/'.cache/extension-a-deps'))
base = ROOT/'CATCH/ts_benchmark'
for name, path in [('ts_benchmark', base), ('ts_benchmark.baselines', base/'baselines'),
                   ('ts_benchmark.baselines.catch', base/'baselines/catch')]:
    if name not in sys.modules:
        module = types.ModuleType(name); module.__path__ = [str(path)]; sys.modules[name] = module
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


def build(arm, seed, device=None):
    device = device or CONFIG['device']
    assert arm in N['arms']
    torch.manual_seed(seed)
    model = CATCHModel(SimpleNamespace(**N['backbone'])).cpu()
    generator = model.mask_generator
    original_forward, original_sample = generator.forward, generator._bernoulli_gumbel_rsample
    channels = N['backbone']['c_in']; patches = 8
    oracle = torch.eye(channels, device=device); oracle[0, 1] = oracle[1, 0] = 1
    def mask_forward(self, x):
        probability = self.generator(x)
        batch = len(x)//patches
        self.last_probability = probability.detach().reshape(batch, patches, channels, channels)
        if arm == 'released': return original_forward(x)
        if arm == 'shared':
            probability = probability.reshape(batch, patches, channels, channels).mean(1, keepdim=True).expand(-1, patches, -1, -1).reshape_as(probability)
        sampled = original_sample(probability).reshape(batch, patches, channels, channels)
        if arm == 'shared': sampled = sampled[:, :1].expand(-1, patches, -1, -1)
        elif arm == 'independent': sampled = torch.eye(channels, device=x.device).expand_as(sampled)
        elif arm == 'all_open': sampled = torch.ones_like(sampled)
        elif arm == 'oracle_mask': sampled = oracle.expand_as(sampled)
        eye = torch.eye(channels, device=x.device); mask = sampled*(1-eye)+eye
        self.last_mask = mask.detach()
        return mask.reshape(-1, channels, channels)
    generator.forward = types.MethodType(mask_forward, generator)
    if arm != 'released':
        for layer, _ in model.frequency_transformer.transformer.layers:
            layer.fn.forward = types.MethodType(strict_forward, layer.fn)
    return model.to(device)


def losses(model, x, output, spectrum, dc):
    mse = (output-x).square().mean()
    normalized = model.revin_layer(x, 'transform')
    frequency = (spectrum-torch.fft.fft(normalized, dim=1)).abs().mean()
    return mse+N['auxi_lambda']*frequency+N['dc_lambda']*dc, mse, frequency


def scores(x, prediction):
    error = x-prediction
    time = np.square(error.astype(float)).mean((1, 2))
    patches = np.lib.stride_tricks.sliding_window_view(error.astype(float), 32, axis=1)[:, ::16]
    local = np.abs(np.fft.fft(patches, axis=-1)).mean((2, 3))
    accum = np.zeros((len(x), 128)); counts = np.zeros(128)
    for i in range(local.shape[1]):
        accum[:, i*16:i*16+32] += local[:, i, None]; counts[i*16:i*16+32] += 1
    frequency = (accum/counts).mean(1)
    return dict(time=time, frequency=frequency, joint=time+N['score_lambda']*frequency)


def predict(model, x, seed):
    model.eval(); predictions = []
    with torch.inference_mode():
        for start in range(0, len(x), N['inference_batch_size']):
            torch.manual_seed(seed+start)
            output, frequency, dc = model(torch.from_numpy(x[start:start+N['inference_batch_size']]).to(next(model.parameters()).device))
            assert all(torch.isfinite(value).all() for value in (output, frequency, dc))
            predictions.append(output.cpu().numpy())
    prediction = np.concatenate(predictions)
    return prediction, scores(x, prediction)


def state_hash(model):
    import hashlib
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()
