"""Secondary normal-only prior fits with a separate, explicit source contract."""
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from . import train as base
from .physical import design, validation_density
from .inference import load_model


def main():
    parser = base.parser()
    parser.add_argument("--variant", choices=("physical", "shuffled", "generic"), required=True)
    parser.add_argument("--strength", type=float, required=True)
    args = parser.parse_args()
    assert args.input == "B" and args.mask == "frequency" and args.access == "ordinary"
    assert np.isfinite(args.strength) and args.strength > 0
    matrices, specification = design()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prior = dict(variant=args.variant, strength=args.strength, design=specification)
    if (out / "prior.json").exists():
        if json.loads((out / "prior.json").read_text()) != prior:
            raise ValueError("existing prior specification differs; preserve its receipt")
    else:
        base.write_json(out / "prior.json", prior)
    original_sources = base.source_hashes
    original_step = base.synchronous_step
    original_writer = base.write_json
    def sources():
        files = original_sources()
        for name in ("physical.py", "prior_train.py"):
            files[name] = base.sha256(Path(__file__).parent / name)
        files["prior_specification"] = hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
        return files
    selected = torch.as_tensor(matrices[args.variant], device=args.device)
    def step(model, optimizer, batch, targets, noise, dropout_seed, *, audit=False):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(batch, targets=targets, gumbel_noise=noise, dropout_seed=dropout_seed)
        mse = base.reconstruction_loss(output, batch, targets, model.config.target_count)
        penalty = (2 * output.logits).sigmoid()[..., selected].mean()
        loss = mse + .005 * output.dcl + args.strength * penalty
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite secondary prior objective")
        diagnostic = base.gradient_audit(model, output, mse, targets) if audit else None
        metrics = dict(mse=float(mse.detach()), dcl=float(output.dcl.detach()),
                       loss=float(loss.detach()), prior_penalty=float(penalty.detach()))
        if audit:
            metrics.update(base.mask_statistics(output))
            gradient = torch.autograd.grad(args.strength * penalty, tuple(model.mask_generator.parameters()),
                                           retain_graph=True)
            metrics["prior_gradient_norm"] = float(torch.sqrt(sum(g.square().sum() for g in gradient)))
        loss.backward()
        for group in optimizer.param_groups:
            parameters = [p for p in group["params"] if p.grad is not None]
            norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
            metrics[group["name"] + "_gradient_norm"] = float(norm)
        optimizer.step()
        return metrics, diagnostic
    def training_writer(path, value):
        if Path(path).resolve() == (out / "status.json").resolve() and value.get("status") == "COMPLETED":
            value = {**value, "status": "TRAINED_AWAITING_DENSITY", "stage": "validation_density"}
        original_writer(path, value)

    base.source_hashes = sources
    base.synchronous_step = step
    base.write_json = training_writer
    stage, fit = "training", None
    try:
        # The frozen base trainer owns training failures and resume safeguards.
        # Its completion is provisional until this wrapper writes both receipts.
        fit = base.train(args)
        stage = "load_selected_checkpoint"
        model, _ = load_model(out / fit["best_checkpoint"], device=args.device)
        stage = "validation_density"
        density = validation_density(model, args.data_dir)
        fit.update(family="physical", prior=prior, validation_density=density)
        stage = "write_density_receipt"
        original_writer(out / "density.json", density)
        stage = "write_augmented_fit"
        original_writer(out / "fit.json", fit)
        original_writer(out / "status.json", dict(status="COMPLETED", stage="complete",
            updates=fit["updates"], best_update=fit["best_update"],
            density_sha256=base.sha256(out / "density.json"),
            fit_sha256=base.sha256(out / "fit.json")))
    except BaseException:
        if stage != "training":
            original_writer(out / "status.json", dict(status="FAILED", stage=stage,
                updates=fit["updates"], best_update=fit["best_update"],
                traceback=traceback.format_exc()))
        raise
    finally:
        base.source_hashes = original_sources
        base.synchronous_step = original_step
        base.write_json = original_writer


if __name__ == "__main__":
    main()
