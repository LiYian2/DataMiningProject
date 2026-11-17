"""CPU semantic checks and an optional device/batch preflight; no real-data fitting."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

try:
    from .model import (ModelConfig, initialize_model, paired_gumbels, paired_dropout, strict_attention,
                        reconstruction_loss, gradient_audit, make_optimizer, mask_statistics,
                        dynamical_contrastive_loss, state_digest)
    from .inference import predict_windows
    from .train import synchronous_step
except ImportError:
    from model import (ModelConfig, initialize_model, paired_gumbels, paired_dropout, strict_attention,
                       reconstruction_loss, gradient_audit, make_optimizer, mask_statistics,
                       dynamical_contrastive_loss, state_digest)
    from inference import predict_windows
    from train import synchronous_step

HERE = Path(__file__).resolve().parent


def small_config(**kwargs):
    return ModelConfig(seq_len=32, n_vars=6, target_count=3, d_model=2, cf_dim=8,
                       d_ff=16, e_layers=2, n_heads=2, head_dim=4, **kwargs)


def noise(cfg, n, targets=None, seed=13):
    return paired_gumbels(seed, [("check", i) for i in range(n)],
                           [-1] * n if targets is None else targets, 0, channel_ids=cfg.channel_ids)


def r3_check():
    logits = torch.zeros(1, 1, 3, 3, dtype=torch.float64, requires_grad=True)
    hard = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=torch.float64)[None, None]
    soft = (2 * logits).sigmoid()
    mask = (hard + (soft - soft.detach())).masked_fill(torch.eye(3, dtype=torch.bool), 1)
    scores = torch.tensor([[2, 1, 0], [0, 1, 2], [1, 0, 2]], dtype=torch.float64)[None, None, None]
    attention = strict_attention(scores, mask)
    values = torch.tensor([1., 2., 9.], dtype=torch.float64)
    output = (attention[0, 0, 0, 0] * values).sum()
    gradient = torch.autograd.grad(output, logits, retain_graph=True)[0]
    detached_attention = (scores * mask.unsqueeze(-3)).masked_fill(
        (mask.detach() == 0).unsqueeze(-3), -torch.inf).softmax(-1)
    detached_output = (detached_attention[0, 0, 0, 0] * values).sum()
    blocked_gradient = torch.autograd.grad(detached_output, logits)[0][0, 0, 0, 2]
    torch.testing.assert_close(attention, detached_attention, rtol=1e-14, atol=1e-14)
    assert attention[0, 0, 0, 0, 2] == 0 and gradient[0, 0, 0, 2] > 0
    assert blocked_gradient == 0 and gradient.diagonal(dim1=-2, dim2=-1).count_nonzero() == 0
    return {"attention_row": attention[0, 0, 0, 0].detach().tolist(),
            "closed_logit_gradient": float(gradient[0, 0, 0, 2]),
            "detached_exclusion_closed_gradient": float(blocked_gradient)}


def pairing_checks():
    a = small_config()
    b = replace(a, n_vars=9, channel_ids=())
    first, second = initialize_model(a, 2021), initialize_model(b, 2021)
    for name, value in first.state_dict().items():
        other = second.state_dict()[name]
        if name == "mask_generator.generator.weight":
            other = other[:a.n_vars]
        assert torch.equal(value, other), name
    assert torch.equal(noise(a, 2), noise(b, 2)[:, :a.n_vars, :a.n_vars])
    x, y = torch.ones(2, 31, a.n_vars, 4), torch.ones(2, 31, b.n_vars, 4)
    assert torch.equal(paired_dropout(x, .2, True, 1, "check", a.channel_ids),
                       paired_dropout(y, .2, True, 1, "check", b.channel_ids)[:, :, :a.n_vars])
    return {"common_initial_tensors_equal": True, "gumbels_equal": True, "dropout_equal": True}


def model_semantics():
    results = {}
    for access in ("ordinary", "visible", "hidden"):
        cfg = small_config(access=access)
        model = initialize_model(cfg, 12)
        torch.manual_seed(19)
        x = torch.randn(4, cfg.seq_len, cfg.n_vars)
        selected = torch.tensor([0, 1, 2, 0]) if access != "ordinary" else None
        output = model(x, targets=selected, gumbel_noise=noise(cfg, 4, selected), dropout_seed=123)
        mse = reconstruction_loss(output, x, selected, cfg.target_count)
        gradients = gradient_audit(model, output, mse, selected)
        for loss in ("MSE", "DCL"):
            assert gradients[loss]["finite"]
            assert gradients[loss]["open"]["norm"] > 0
            assert gradients[loss]["closed"]["norm"] > 0
            assert gradients[loss]["self"]["norm"] == 0
            assert gradients[loss]["generator_gradient_norm"] > 0
        if access == "hidden":
            assert gradients["hidden_query_logit_max_abs"] == 0
            assert gradients["hidden_query_keep_probability_max_error"] == 0
            for loss in ("MSE", "DCL"):
                assert gradients[loss]["hidden_query_weight_contribution_norm"] == 0
        metrics = mask_statistics(output)
        assert metrics["blocked_attention_max"] == 0
        assert metrics["attention_row_sum_error"] < 1e-6
        results[access] = {"gradients": gradients, "mask": metrics}
    return results


def shared_and_independent_checks():
    cfg = small_config(mask_mode="shared")
    model = initialize_model(cfg, 17).eval()
    with torch.no_grad():
        model.mask_generator.generator.weight.normal_(0, .1)
    x = torch.randn(2, cfg.seq_len, cfg.n_vars)
    g = noise(cfg, 2)
    out = model(x, gumbel_noise=g)
    assert torch.equal(out.logits, out.raw_logits.mean(1, keepdim=True).expand_as(out.raw_logits))
    assert torch.equal(out.mask, out.mask[:, :1].expand_as(out.mask))
    changed = x.clone()
    changed[:, :, cfg.target_count:] = 12 * torch.randn_like(changed[:, :, cfg.target_count:])
    eye = torch.eye(cfg.n_vars)
    a = model(x, gumbel_noise=g, mask_override=eye).prediction[:, :, :cfg.target_count]
    b = model(changed, gumbel_noise=g, mask_override=eye).prediction[:, :, :cfg.target_count]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    return {"shared_graphs_equal": True, "independent_prediction_max_change": float((a - b).abs().max().detach())}


def access_invariance_all15():
    cfg = replace(small_config(access="hidden"), n_vars=32, target_count=15, channel_ids=())
    model = initialize_model(cfg, 3).eval()
    x = torch.randn(15, cfg.seq_len, cfg.n_vars)
    targets = torch.arange(15)
    changed = x.clone()
    changed[targets, :, targets] = 13 + 7 * x[targets, :, targets].flip(1)
    g = noise(cfg, 15, targets)
    a, b = [model(v, targets=targets, gumbel_noise=g) for v in (x, changed)]
    assert torch.equal(a.prediction, b.prediction)
    assert torch.count_nonzero(a.mean[targets, 0, targets]) == 0
    assert torch.all(a.stdev[targets, 0, targets] == 1)
    visible = initialize_model(replace(cfg, access="visible"), 3).eval()
    v = visible(x, targets=targets, gumbel_noise=g)
    assert torch.equal(v.mean[targets, 0, targets], a.mean[targets, 0, targets])
    assert torch.equal(v.stdev[targets, 0, targets], a.stdev[targets, 0, targets])
    return {"target_views": 15, "hidden_arbitrary_replacement_max_change": 0.0,
            "selected_statistics_visible_and_hidden": [0, 1]}


def inference_checks():
    result = {}
    for access in ("ordinary", "hidden"):
        cfg = small_config(access=access)
        model = initialize_model(cfg, 41)
        windows = np.random.default_rng(4).normal(size=(3, cfg.seq_len, cfg.n_vars)).astype(np.float32)
        ids = [("record", 1000 + i) for i in range(3)]
        first = predict_windows(model, windows, ids, 41, draws=8, batch_size=1)
        second = predict_windows(model, windows[::-1].copy(), ids[::-1], 41, draws=8, batch_size=7)
        worst = 0.0
        for key in first:
            delta = float(np.max(np.abs(first[key] - second[key][::-1])))
            worst = max(worst, delta)
            np.testing.assert_allclose(first[key], second[key][::-1], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(first["energy"], first["mean_error_energy"] + first["prediction_variance"],
                                   rtol=2e-6, atol=2e-6)
        result[access] = {"reordered_batch_max_numerical_difference": worst,
                          "draws": 8, "decomposition_passed": True}
    return result


def optimizer_checks():
    cfg = small_config()
    first, reference = initialize_model(cfg, 12), initialize_model(cfg, 12)
    optimizer = make_optimizer(first)
    ref_groups = make_optimizer(reference).param_groups
    separate = [torch.optim.Adam(group["params"], lr=group["lr"]) for group in ref_groups]
    x = torch.randn(3, cfg.seq_len, cfg.n_vars)
    for step in range(3):
        g = noise(cfg, 3, seed=19 + step)
        synchronous_step(first, optimizer, x, None, g, 100 + step)
        reference.train()
        for opt in separate:
            opt.zero_grad(set_to_none=True)
        out = reference(x, gumbel_noise=g, dropout_seed=100 + step)
        loss = reconstruction_loss(out, x, target_count=cfg.target_count) + .005 * out.dcl
        loss.backward()
        for opt in separate:
            opt.step()
        for name, parameter in first.state_dict().items():
            assert torch.equal(parameter, reference.state_dict()[name]), name
    return {"steps": 3, "simultaneous_current_gradient_reference_equal": True,
            "final_state_sha256": state_digest(first)}


def released_forward_equivalence():
    root = HERE.parents[1]
    sys.path.insert(0, str(root / "CATCH"))
    from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
    from ts_benchmark.baselines.catch.utils.ch_discover_loss import DynamicalContrastiveLoss
    cfg = ModelConfig(seq_len=256, n_vars=29)
    ours = initialize_model(cfg, 81).eval()
    options = {**cfg.receipt(), "c_in": cfg.n_vars, "affine": 0, "subtract_last": 0}
    released = CATCHModel(SimpleNamespace(**options)).eval()
    def copy(destination, source):
        destination.load_state_dict(source.state_dict())
    copy(released.mask_generator.generator[0], ours.mask_generator.generator)
    copy(released.frequency_transformer.to_patch_embedding[0], ours.patch_embedding)
    copy(released.frequency_transformer.mlp_head, ours.projection)
    for (attention, ff), block in zip(released.frequency_transformer.transformer.layers, ours.blocks):
        copy(attention.norm, block.attention_norm)
        copy(ff.norm, block.ff_norm)
        for name in ("to_q", "to_k", "to_v"):
            copy(getattr(attention.fn, name), getattr(block, name))
        copy(attention.fn.to_out[0], block.to_out)
        copy(ff.fn.net[0], block.ff1)
        copy(ff.fn.net[3], block.ff2)
    for name in ("get_r", "get_i", "ircom"):
        copy(getattr(released, name), getattr(ours, name))
    for destination, source in ((released.head_f1, ours.head_real), (released.head_f2, ours.head_imag)):
        for i in range(3):
            copy(getattr(destination, f"linear{i + 1}"), source.residual[i])
        copy(destination.linear4, source.output)
    released.mask_generator.forward = lambda x: torch.ones(x.shape[0], cfg.n_vars, cfg.n_vars, device=x.device)
    x = torch.randn(2, cfg.seq_len, cfg.n_vars)
    with torch.inference_mode():
        a = ours(x, gumbel_noise=noise(cfg, 2), mask_override=torch.ones(cfg.n_vars, cfg.n_vars))
        b, frequency, dcl = released(x)
    torch.testing.assert_close(a.prediction, b, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(a.frequency, frequency, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(a.dcl, dcl, rtol=1e-6, atol=1e-6)
    q, k = torch.randn(3, 2, 5, 4), torch.randn(3, 2, 5, 4)
    scores = q @ k.transpose(-1, -2)
    norm = q.norm(dim=-1, keepdim=True) * k.norm(dim=-1).unsqueeze(-2)
    mask = (torch.rand(3, 5, 5) > .5).float().masked_fill(torch.eye(5, dtype=torch.bool), 1)
    original = DynamicalContrastiveLoss(temperature=.07, k=.5)(scores, mask, norm)
    stable = dynamical_contrastive_loss(scores, q, k, mask, .07, .5)
    torch.testing.assert_close(stable, original, rtol=1e-6, atol=1e-6)
    return {"prediction_max_abs": float((a.prediction - b).abs().max()),
            "frequency_max_abs": float((a.frequency - frequency).abs().max()),
            "DCL_stable_vs_published_abs": float((stable - original).abs()),
            "released_commit": "3647c69be5eb56649b072596cf89098e689e20c3"}


def preflight(length, batch_size, device):
    cfg = ModelConfig(seq_len=length, n_vars=32, access="hidden")
    model = initialize_model(cfg, 9001, device)
    optimizer = make_optimizer(model)
    x = torch.randn(batch_size, length, 32, device=device)
    targets = torch.arange(batch_size, device=device) % 15
    g = paired_gumbels(9001, [("preflight", i) for i in range(batch_size)], targets.cpu().tolist(),
                        0, device=device, channel_ids=cfg.channel_ids)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(3):
        metrics, gradients = synchronous_step(model, optimizer, x, targets, g, i, audit=(i == 0))
        if i == 0:
            audit = gradients
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return {"length": length, "batch_size": batch_size, "device": str(device),
            "three_update_seconds": time.perf_counter() - start,
            "parameters": sum(p.numel() for p in model.parameters()), "metrics": metrics,
            "gradients": audit, "config": cfg.receipt(),
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if str(device).startswith("cuda") else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=2048, choices=(256, 512, 2048))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-reference", action="store_true", help="local dependency-limited smoke only; full acceptance requires reference")
    parser.add_argument("--preflight", action="store_true", help="profile requested device/shape instead of CPU semantics")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.preflight:
        result = {"preflight": preflight(args.length, args.batch_size, args.device)}
    else:
        result = {"R3": r3_check(), "pairing": pairing_checks(), "gradients": model_semantics(),
                  "graphs": shared_and_independent_checks(), "access": access_invariance_all15(),
                  "inference": inference_checks(), "optimizer": optimizer_checks(),
                  "released_equivalence": ({"status": "SKIPPED_DEPENDENCY_LIMITED"} if args.skip_reference
                                             else released_forward_equivalence())}
    result["status"] = "PASS"
    result["torch"] = str(torch.__version__)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
