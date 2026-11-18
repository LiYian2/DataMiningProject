"""Stateless CATCH window inference and auditable residual decomposition."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch

try:
    from .model import ModelConfig, StudyCATCH, paired_gumbels
except ImportError:
    from model import ModelConfig, StudyCATCH, paired_gumbels


@torch.inference_mode()
def predict_windows(model, windows, identities, training_seed, *, draws=8, batch_size=32):
    """Return [window,time,target] mean residual², mean error² and variance.

    Each window/view/draw receives its own canonical Gumbels. All15 target views
    are evaluated for access models. batch_size limits actual model examples,
    including views; it never multiplies the inference allocation by15.
    """
    cfg = model.config
    windows = np.asarray(windows, dtype=np.float32)
    if windows.shape[1:] != (cfg.seq_len, cfg.n_vars) or len(windows) != len(identities):
        raise ValueError("window shapes or identities do not match")
    if not len(windows) or draws < 1 or batch_size < 1:
        raise ValueError("nonempty windows and positive draw/batch counts required")
    if not np.isfinite(windows).all():
        raise ValueError("nonfinite inference input")
    device = next(model.parameters()).device
    model.eval()
    shape = (len(windows), cfg.seq_len, cfg.target_count)
    sums = np.zeros(shape, dtype=np.float64)
    squared = np.zeros(shape, dtype=np.float64)
    errors = np.zeros(shape, dtype=np.float64)
    truth = windows[:, :, :cfg.target_count].astype(np.float64)
    targets = [-1] if cfg.access == "ordinary" else range(cfg.target_count)
    tasks = [(w, int(j)) for w in range(len(windows)) for j in targets]
    for draw in range(draws):
        for offset in range(0, len(tasks), batch_size):
            current = tasks[offset:offset + batch_size]
            indices = [w for w, _ in current]
            views = [j for _, j in current]
            x = torch.from_numpy(np.stack([windows[w] for w in indices])).to(device)
            noise = paired_gumbels(training_seed, [identities[w] for w in indices], views,
                                   draw, device=device, channel_ids=cfg.channel_ids)
            selected = None if cfg.access == "ordinary" else torch.tensor(views, device=device)
            output = model(x, gumbel_noise=noise, targets=selected)
            prediction = output.prediction.cpu().numpy().astype(np.float64)
            if not np.isfinite(prediction).all() or not bool(torch.isfinite(output.dcl)):
                raise FloatingPointError("nonfinite prediction or DCL")
            for i, (window, target) in enumerate(current):
                if target < 0:
                    value = prediction[i, :, :cfg.target_count]
                    sums[window] += value
                    squared[window] += value * value
                    errors[window] += (truth[window] - value) ** 2
                else:
                    value = prediction[i, :, target]
                    sums[window, :, target] += value
                    squared[window, :, target] += value * value
                    errors[window, :, target] += (truth[window, :, target] - value) ** 2
    mean = sums / draws
    variance = np.maximum(squared / draws - mean * mean, 0)
    mean_error = (truth - mean) ** 2
    energy = errors / draws
    if not np.allclose(energy, mean_error + variance, rtol=1e-8, atol=1e-10):
        raise AssertionError("mean residual² decomposition failed")
    return {"energy": energy.astype(np.float32), "mean_prediction": mean.astype(np.float32),
            "mean_error_energy": mean_error.astype(np.float32),
            "prediction_variance": variance.astype(np.float32)}


def load_model(checkpoint, device="cpu"):
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if payload.get("format") != "catch-redesign-20261118-v1":
        raise ValueError("unknown checkpoint format")
    model = StudyCATCH(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload
