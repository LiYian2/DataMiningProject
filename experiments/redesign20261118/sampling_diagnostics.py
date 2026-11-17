"""Per-draw frequency scoring and optional independent draw streams.

This wrapper leaves frozen inference.py and training dependencies unchanged.
It temporarily wraps the sampler and observes forward outputs in one process;
call it serially, not from concurrent threads sharing the same Python module.
"""
from __future__ import annotations
import numpy as np
import torch

try:
    from . import inference as frozen_inference
except ImportError:
    import inference as frozen_inference


def frequency_error(truth, prediction, patch_size=32):
    """Local complex-modulus FFT error, with geometric coverage (including zero).

    FFT(prediction-truth) is the same complex residual as FFT(prediction)-FFT(truth).
    Patch stride is one. This operates on each sampled prediction in original
    fit-standardized coordinates; the decoder's intermediate spectrum is not used.
    """
    if truth.shape != prediction.shape or truth.ndim != 3 or truth.shape[1] < patch_size:
        raise ValueError("frequency scoring needs matched [batch,time,channel] with time>=32")
    residual = prediction - truth
    patches = residual.unfold(1, patch_size, 1)
    patch_energy = torch.fft.fft(patches, dim=-1).abs().mean(dim=-1)
    cumulative = torch.cat((torch.zeros_like(patch_energy[:, :1], dtype=torch.float64), patch_energy.cumsum(dim=1, dtype=torch.float64)), dim=1)
    length, count = truth.shape[1], patch_energy.shape[1]
    positions = torch.arange(length, device=truth.device)
    left = (positions - patch_size + 1).clamp(min=0, max=count)
    right = (positions + 1).clamp(max=count)
    return (cumulative[:, right] - cumulative[:, left]) / (right - left)[None, :, None]


@torch.inference_mode()
def predict_with_diagnostics(model, windows, identities, training_seed, *, draws=8,
                             batch_size=32, draw_offset=0, include_frequency=True):
    """Preserve TIME core and append the mean of per-draw local FREQ energies."""
    if draw_offset < 0:
        raise ValueError("draw_offset must be nonnegative")
    windows = np.asarray(windows, dtype=np.float32)
    cfg = model.config
    identity_index = {(str(record), int(timestamp)): i for i, (record, timestamp) in enumerate(identities)}
    if len(identity_index) != len(identities):
        raise ValueError("window identities must be unique within one inference call")
    frequency_sum = np.zeros((len(windows), cfg.seq_len, cfg.target_count), dtype=np.float64)
    visits = np.zeros((len(windows), cfg.target_count), dtype=np.int64)
    current = []
    original_sampler = frozen_inference.paired_gumbels

    def sampler(seed, batch_identities, targets, draw, **kwargs):
        current[:] = [(identity_index[(str(record), int(timestamp))], int(target))
                      for (record, timestamp), target in zip(batch_identities, targets)]
        return original_sampler(seed, batch_identities, targets, draw + draw_offset, **kwargs)

    def capture(module, args, kwargs, output):
        if not include_frequency:
            return
        truth = args[0]
        if len(current) != len(truth):
            raise AssertionError("sampler and forward sample identities differ")
        if cfg.access == "ordinary":
            values = frequency_error(truth[:, :, :cfg.target_count],
                                     output.prediction[:, :, :cfg.target_count]).cpu().numpy()
            for i, (window, target) in enumerate(current):
                assert target == -1
                frequency_sum[window] += values[i]
                visits[window] += 1
        else:
            target = kwargs["targets"]
            rows = torch.arange(len(truth), device=truth.device)
            values = frequency_error(truth[rows, :, target].unsqueeze(-1),
                                     output.prediction[rows, :, target].unsqueeze(-1)).cpu().numpy()[..., 0]
            for i, (window, selected) in enumerate(current):
                assert selected == int(target[i])
                frequency_sum[window, :, selected] += values[i]
                visits[window, selected] += 1

    frozen_inference.paired_gumbels = sampler
    handle = model.register_forward_hook(capture, with_kwargs=True) if include_frequency else None
    try:
        result = frozen_inference.predict_windows(model, windows, identities, training_seed,
                                                   draws=draws, batch_size=batch_size)
    finally:
        frozen_inference.paired_gumbels = original_sampler
        if handle is not None:
            handle.remove()
    if include_frequency:
        if not np.all(visits == draws):
            raise AssertionError("frequency aggregation did not visit every target/draw exactly once")
        frequency = (frequency_sum / draws).astype(np.float32)
        result["frequency_energy"] = frequency
        result["joint_energy"] = result["energy"] + np.float32(.05) * frequency
    return result

