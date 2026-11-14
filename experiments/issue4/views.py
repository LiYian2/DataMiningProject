"""Matched industrial target views using the trained R50 frequency-mask procedure."""
import sys
from types import SimpleNamespace

import numpy as np
import torch

from base import ROOT, WIDTH, read

sys.path.insert(0, str(ROOT / "experiments/context"))
from strict_mask_screen import strict_attention
from trained_mask import CATCHModel, seed
from trained_mask_model import install_control
sys.path.insert(0, str(ROOT / "experiments/evidence_paths"))
from target_paths import install_target_paths, selected_loss


def build(training_seed):
    cfg = SimpleNamespace(**read(ROOT / "experiments/reproduce/backbone_config.json"))
    seed(training_seed)
    model = CATCHModel(cfg)
    install_control(model, "frequency")
    model = model.cuda()
    strict_attention(model)
    control = install_target_paths(model, "visible", "fixed")
    return model, control


def model_input(batch, targets, cell):
    """Fit-standardized units. Ground truth always stays in the caller's batch."""
    visible, context = cell.split("-")
    assert visible in ("visible", "hidden") and context in ("real", "copy")
    x = batch.clone()
    if context == "copy":
        x[:, :, 29:32] = batch[:, :, :3]
    if visible == "hidden":
        rows = torch.arange(len(x), device=x.device)
        x[rows, :, targets] = 0
        if context == "copy":
            copied = targets < 3
            x[rows[copied], :, 29 + targets[copied]] = 0
    return x


def forward(model, control, batch, targets, cell):
    x = model_input(batch, targets, cell)
    control.set_selected_target(targets.cpu())
    pred, _, contrastive = model(x)
    return pred, contrastive


def adam(model):
    main = [p for name, p in model.named_parameters() if "mask_generator" not in name]
    return torch.optim.Adam([{"params": main, "lr": 1e-4},
                             {"params": model.mask_generator.parameters(), "lr": 1e-5}])


def update(model, control, opt, batch, targets, cell, rng):
    model.train()
    seed(rng)
    opt.zero_grad(set_to_none=True)
    pred, dc = forward(model, control, batch, targets, cell)
    mse = selected_loss(pred, batch, targets)
    loss = mse + .005 * dc
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    return float(mse.detach()), float(loss.detach())


@torch.inference_mode()
def predict_window(model, control, window, cell, rng):
    model.eval()
    targets = torch.arange(15, device="cuda")
    batch = torch.from_numpy(np.array(window, dtype=np.float32, order="C", copy=True)).cuda()
    assert batch.shape == (WIDTH, 50)
    seed(rng)
    pred, dc = forward(model, control, batch.expand(15, -1, -1), targets, cell)
    result = pred[targets, :, targets].T
    assert torch.isfinite(result).all() and torch.isfinite(dc)
    return result.cpu().numpy()


@torch.inference_mode()
def exclusion_checks(model, control, window, cell):
    model.eval()
    targets = torch.arange(15, device="cuda")
    clean = torch.from_numpy(np.array(window, dtype=np.float32, copy=True)).cuda().repeat(15, 1, 1)
    changed = clean.clone()
    changed[targets, :, targets] = 7 + 3 * changed[targets, :, targets].flip(1)
    # Direct copies are rebuilt from the changed source, including slots 29, 30 and 31.
    inputs = [model_input(x, targets, cell) for x in (clean, changed)]
    if cell.startswith("hidden"):
        assert torch.equal(*inputs)
        assert torch.count_nonzero(inputs[0][targets, :, targets]) == 0
        if cell.endswith("copy"):
            assert torch.count_nonzero(inputs[0][targets[:3], :, 29+targets[:3]]) == 0
    result = []
    for x in (clean, changed):
        seed(99123)
        pred, _ = forward(model, control, x, targets, cell)
        result.append(pred[targets, :, targets])
    differences = (result[1]-result[0]).abs().amax(1).cpu().tolist()
    if cell.startswith("hidden"):
        assert max(differences) == 0
    return differences
