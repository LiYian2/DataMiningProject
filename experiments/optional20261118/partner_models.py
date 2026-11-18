"""Normal-only fitting, frozen CATCH scoring, and explicit classical diagnostics."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
from pathlib import Path
import platform
import time
import numpy as np
import torch

from experiments.redesign20261118.model import (ModelConfig, initialize_model, make_optimizer,
    paired_gumbels, stable_seed, state_digest, reconstruction_loss, gradient_audit, mask_statistics)
from experiments.redesign20261118.inference import predict_windows, load_model
from experiments.redesign20261118.sampling_diagnostics import predict_with_diagnostics
from .partner_data import (SPEC, BANDS, SIGNS, split, fit_scaler, standardize, identities,
                           partner, array_sha)
from .partner_common import write, sha, require


def configure(device):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device == "cuda":
        require(torch.cuda.is_available(), "Assigned GPU is unavailable")
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                device=device, device_name=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                configured_cpu_threads=torch.get_num_threads())


def config(cell):
    return ModelConfig(**SPEC["model"], mask_mode=cell["arm"])


def save_checkpoint(path, model, cell, update, validation, initial, order_digest):
    torch.save(dict(format="catch-redesign-20261118-v1", optional_scope="partner_30",
                    model_config=asdict(model.config), model=model.state_dict(), cell=cell,
                    update=update, validation_mse=validation, initial_state_sha256=initial,
                    order_prefix_sha256=order_digest, model_state_sha256=state_digest(model)), path)


def train_cell(folder, cell, device, *, smoke=False):
    """Fixed updates and normal MSE selection only. Smoke never opens test role."""
    folder = Path(folder); environment = configure(device)
    counts = dict(fit=64, validation=32) if smoke else SPEC["split_sizes"]
    updates, every, batch, draws = (4, 2, 16, 2) if smoke else (
        SPEC["updates"], SPEC["validation_every"], SPEC["batch_size"], SPEC["draws"])
    raw = {role: split(cell, role, count=counts[role]) for role in ("fit", "validation")}
    scaler = fit_scaler(raw["fit"]); write(folder / "scaler.json", scaler)
    data = {role: standardize(x, scaler) for role, x in raw.items()}
    model = initialize_model(config(cell), cell["model_seed"], device)
    optimizer = make_optimizer(model); initial = state_digest(model)
    order_digest = hashlib.sha256(); history = []; gradient = []
    epoch = 0; order = []; cursor = 0; best = None; best_update = None
    start = time.perf_counter(); accumulated = []; total_validation = 0.
    for update in range(1, updates+1):
        if cursor + batch > len(order):
            epoch += 1
            order = np.random.default_rng(stable_seed(cell["model_seed"], "partner-order", epoch)).permutation(len(data["fit"]))
            cursor = 0
        indices = order[cursor:cursor+batch]; cursor += batch
        order_digest.update(np.asarray(indices, dtype="<i8").tobytes())
        x = torch.from_numpy(data["fit"][indices]).to(device)
        noise = paired_gumbels(cell["model_seed"], identities(cell, "fit", indices), [-1]*len(indices), update,
                               stream="training", device=device, channel_ids=model.config.channel_ids)
        model.train(); optimizer.zero_grad(set_to_none=True)
        output = model(x, gumbel_noise=noise, dropout_seed=stable_seed(cell["model_seed"], "partner-dropout", update))
        mse = reconstruction_loss(output, x, target_count=4); loss = mse + .005*output.dcl
        require(bool(torch.isfinite(loss)), "Nonfinite normal training objective")
        if update in (1, updates):
            diagnostic = gradient_audit(model, output, mse)
            gradient.append(dict(update=update, gradient=diagnostic, mask=mask_statistics(output)))
        loss.backward()
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], float("inf"), error_if_nonfinite=True)
        optimizer.step()
        accumulated.append((float(mse.detach()), float(output.dcl.detach()), float(loss.detach())))
        if update % every == 0 or update == updates:
            tick = time.perf_counter()
            prediction = predict_windows(model, data["validation"], identities(cell, "validation", range(len(data["validation"]))),
                                         cell["model_seed"], draws=draws, batch_size=batch)
            per_channel = prediction["energy"].astype(np.float64).mean(axis=(0, 1))
            value = float(per_channel.mean()); validation_seconds = time.perf_counter()-tick
            total_validation += validation_seconds
            if best is None or value < best:
                best, best_update = value, update
                save_checkpoint(folder / "best.pt", model, cell, update, value, initial, order_digest.hexdigest())
            mean_loss = np.asarray(accumulated).mean(0); accumulated = []
            row = dict(update=update, epoch=epoch, train_mse=float(mean_loss[0]), train_dcl=float(mean_loss[1]),
                       train_objective=float(mean_loss[2]), validation_mse=value,
                       validation_target0_mse=float(per_channel[0]), validation_by_channel=per_channel.tolist(),
                       best_update=best_update, best_validation_mse=best, elapsed_seconds=time.perf_counter()-start,
                       validation_seconds=validation_seconds)
            history.append(row)
            print(f"{cell['id']} update={update}/{updates} normal_validation={value:.8g} best={best_update}", flush=True)
    save_checkpoint(folder / "terminal.pt", model, cell, updates, history[-1]["validation_mse"], initial, order_digest.hexdigest())
    write(folder / "history.json", history); write(folder / "gradient_audit.json", gradient)
    details = dict(cell=cell, fixture=smoke, updates=updates, batch_size=batch, validation_draws=draws,
        validation_every=every, validation_points=len(history), best_update=best_update,
        best_validation_mse=best, terminal_validation_mse=history[-1]["validation_mse"],
        normal_input_array_sha256={role: array_sha(x) for role, x in raw.items()},
        initial_state_sha256=initial, order_prefix_sha256=order_digest.hexdigest(),
        model_configuration=model.config.receipt(), parameters=sum(x.numel() for x in model.parameters()),
        checkpoint_sha256={choice: sha(folder / f"{choice}.pt") for choice in SPEC["choices"]},
        scaler_sha256=sha(folder / "scaler.json"), environment=environment,
        seconds=time.perf_counter()-start, validation_seconds=total_validation,
        peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()) if device == "cuda" else None,
        training_scope="normal-only; fixed update cap, not a convergence claim")
    write(folder / "fit.json", details)
    return details


def model_scores(checkpoint, raw, scaler, cell, role, indices, device):
    model, payload = load_model(checkpoint, device)
    require(payload.get("optional_scope") == "partner_30" and payload["cell"] == cell,
            "Checkpoint is not this partner candidate")
    result = predict_with_diagnostics(model, standardize(raw, scaler), identities(cell, role, indices),
                                     cell["model_seed"], draws=SPEC["draws"], batch_size=SPEC["inference_batch_size"])
    time_value = result["energy"][:, :, 0].astype(np.float64).mean(1)
    freq_value = result["frequency_energy"][:, :, 0].astype(np.float64).mean(1)
    scores = dict(TIME=time_value, FREQ=freq_value, JOINT=time_value+.05*freq_value)
    require(all(np.isfinite(value).all() for value in scores.values()), "Nonfinite frozen score")
    diagnostics = dict(all_channel_time_mse=float(result["energy"].astype(np.float64).mean()),
        target0_time_mse=float(time_value.mean()),
        target0_mean_error=float(result["mean_error_energy"][:, :, 0].astype(np.float64).mean()),
        target0_prediction_variance=float(result["prediction_variance"][:, :, 0].astype(np.float64).mean()),
        decomposition_max_error=float(np.abs(result["energy"].astype(np.float64)-
            result["mean_error_energy"].astype(np.float64)-result["prediction_variance"].astype(np.float64)).max()))
    return scores, diagnostics


@torch.inference_mode()
def normal_mask_profile(checkpoint, raw, scaler, cell, device):
    model, _ = load_model(checkpoint, device); x = standardize(raw, scaler)
    probabilities = []; hard = []; audits = []
    for start in range(0, len(x), SPEC["inference_batch_size"]):
        indices = list(range(start, min(start+SPEC["inference_batch_size"], len(x))))
        noise = paired_gumbels(cell["model_seed"], identities(cell, "validation", indices), [-1]*len(indices), 0,
                               device=device, channel_ids=model.config.channel_ids)
        output = model(torch.from_numpy(x[indices]).to(device), gumbel_noise=noise)
        probability = torch.sigmoid(2*output.logits)
        eye = torch.eye(4, dtype=torch.bool, device=device)
        probability[:, :, eye] = 1
        probabilities.append(probability.cpu().numpy()); hard.append(output.mask.cpu().numpy())
        audits.append(mask_statistics(output))
    p, h = np.concatenate(probabilities), np.concatenate(hard)
    require(max(row["blocked_attention_max"] for row in audits) == 0, "Strict attention leaked")
    if cell["arm"] == "shared":
        require(np.array_equal(h, np.broadcast_to(h[:, :1], h.shape)), "Shared graph varies by patch")
    return dict(expected_keep_by_patch=p.astype(np.float64).mean(0).tolist(),
                hard_keep_by_patch=h.astype(np.float64).mean(0).tolist(),
                offdiagonal_expected_density=float(p[..., ~np.eye(4, dtype=bool)].mean()),
                blocked_attention_max=max(row["blocked_attention_max"] for row in audits),
                sampled_across_patch_std=float(h.std(1).mean()),
                input_array_sha256=array_sha(raw), mask_draw=0, normal_role="validation")


def spectrum(x):
    return np.fft.rfft(x.astype(np.float64), axis=1, norm="ortho")


def fit_baselines(raw, scaler, condition):
    z = spectrum(standardize(raw, scaler)); raw_z = spectrum(raw)
    coefficients = []; residual_scale = []; power = []; known_scale = []
    for band, (left, right) in enumerate(BANDS):
        inputs = z[:, left:right, 1:].reshape(-1, 3); target = z[:, left:right, 0].reshape(-1)
        coefficient = np.linalg.solve(inputs.conj().T@inputs/len(inputs)+SPEC["ridge_penalty"]*np.eye(3),
                                      inputs.conj().T@target/len(inputs))
        coefficients.append(coefficient)
        residual_scale.append(max(float(np.mean(np.abs(target-inputs@coefficient)**2)), 1e-12))
        power.append(np.log(np.maximum(np.mean(np.abs(z[:, left:right, 0])**2, axis=1), 1e-12)))
        other = partner(condition, band)
        known_scale.append(max(float(np.mean(np.abs(raw_z[:, left:right, 0]-SIGNS[band]*raw_z[:, left:right, other])**2)), 1e-12)
                           if other is not None else 1.)
    power = np.stack(power, axis=1)
    return dict(ridge_coefficients=np.stack(coefficients), ridge_scale=np.asarray(residual_scale),
                power_mean=power.mean(0), power_scale=np.maximum(power.std(0), 1e-12), known_scale=np.asarray(known_scale))


def baseline_scores(raw, scaler, condition, fitted):
    z = spectrum(standardize(raw, scaler)); raw_z = spectrum(raw)
    ridge = []; power = []; known = []
    for b, (left, right) in enumerate(BANDS):
        predicted = z[:, left:right, 1:]@fitted["ridge_coefficients"][b]
        ridge.append(np.mean(np.abs(z[:, left:right, 0]-predicted)**2, axis=1)/fitted["ridge_scale"][b])
        log_power = np.log(np.maximum(np.mean(np.abs(z[:, left:right, 0])**2, axis=1), 1e-12))
        power.append(((log_power-fitted["power_mean"][b])/fitted["power_scale"][b])**2)
        other = partner(condition, b)
        if other is not None:
            known.append(np.mean(np.abs(raw_z[:, left:right, 0]-SIGNS[b]*raw_z[:, left:right, other])**2, axis=1)/fitted["known_scale"][b])
    return dict(band_dense_ridge=np.mean(ridge, axis=0), target_power=np.mean(power, axis=0),
                known_relation=np.mean(known, axis=0) if known else None)


def average_precision(labels, scores):
    labels = np.asarray(labels, bool); scores = np.asarray(scores, np.float64)
    require(labels.shape == scores.shape and labels.ndim == 1 and np.isfinite(scores).all(), "Invalid AP arrays")
    if not labels.any():
        return None
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores)-1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    return float(np.sum(np.diff(np.r_[0, tp])*tp/(ends+1))/tp[-1])


def detection_metrics(clean, changed, indices, prevalence, threshold):
    count = int(np.floor(prevalence*len(clean)))
    require(count > 0 and len(indices) == len(changed) and count <= len(indices), "Invalid fixed prevalence subset")
    scores = clean.copy(); positive = np.asarray(indices[:count], int)
    scores[positive] = changed[:count]
    labels = np.zeros(len(scores), bool); labels[positive] = True
    alarm = scores > threshold
    return dict(prevalence_requested=prevalence, prevalence_actual=float(labels.mean()), records=len(scores),
                positive_records=count, ap=average_precision(labels, scores),
                detected=int(alarm[labels].sum()), recall=float(alarm[labels].mean()),
                false_positive_records=int(alarm[~labels].sum()), fpr=float(alarm[~labels].mean()),
                clean_fpr=float(np.mean(clean > threshold)), threshold=float(threshold),
                positive_index_sha256=array_sha(positive))
