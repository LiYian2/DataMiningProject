"""Fixed-update, synchronous-Adam CATCH fits on prepared normal arrays only."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import socket
import time
import traceback

import numpy as np
import torch

try:
    from .data import COLUMNS_BY_VIEW, load_manifest, load_view, split_segments, window_starts, sha256
    from .model import (ModelConfig, initialize_model, make_optimizer, paired_gumbels, stable_seed,
                        reconstruction_loss, state_digest, mask_statistics, gradient_audit)
    from .inference import predict_windows
except ImportError:
    from data import COLUMNS_BY_VIEW, load_manifest, load_view, split_segments, window_starts, sha256
    from model import (ModelConfig, initialize_model, make_optimizer, paired_gumbels, stable_seed,
                       reconstruction_loss, state_digest, mask_statistics, gradient_audit)
    from inference import predict_windows

HERE = Path(__file__).resolve().parent
FORMAT = "catch-redesign-20261118-v1"


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def source_hashes():
    return {name: sha256(HERE / name) for name in ("model.py", "train.py", "inference.py", "data.py")}


def normal_data(root, view):
    root = Path(root)
    manifest = load_manifest(root)
    arrays, timestamps, inputs = {}, {}, {}
    for record in ("train1", "train2"):
        arrays[record] = load_view(root, record, view)
        timestamps[record] = np.load(root / record / "timestamps.npy", mmap_mode="r", allow_pickle=False)
        for name in (f"{view}.npy", "timestamps.npy"):
            path = root / record / name
            inputs[f"{record}/{name}"] = sha256(path)
        if arrays[record].shape != (len(timestamps[record]), len(COLUMNS_BY_VIEW[view])):
            raise ValueError("prepared normal array shape mismatch")
    return manifest, arrays, timestamps, inputs


def epoch_windows(manifest, length, seed, epoch):
    stride = length // 4
    phase = stable_seed(seed, "epoch-phase", epoch) % stride
    windows = [(record, int(start)) for record in ("train1", "train2")
               for start in window_starts(split_segments(manifest, record, "fit"), length,
                                          stride=stride, phase=phase)]
    if not windows:
        raise ValueError("no legal fit windows")
    order = np.random.default_rng(stable_seed(seed, "epoch-order", epoch)).permutation(len(windows))
    return [windows[i] for i in order], int(phase)


def validation_windows(manifest, length):
    windows = [(record, int(start)) for record in ("train1", "train2")
               for start in window_starts(split_segments(manifest, record, "validation"), length)]
    if not windows or {r for r, _ in windows} != {"train1", "train2"}:
        raise ValueError("both normal runs need legal validation windows")
    return windows


def batch_windows(arrays, timestamps, windows, length):
    values = np.stack([arrays[record][start:start + length] for record, start in windows])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite training or validation input")
    identities = [(record, int(timestamps[record][start].astype("datetime64[ns]").astype(np.int64)))
                  for record, start in windows]
    return values, identities


def synchronous_step(model, optimizer, batch, targets, noise, dropout_seed, *, audit=False):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(batch, targets=targets, gumbel_noise=noise, dropout_seed=dropout_seed)
    mse = reconstruction_loss(output, batch, targets, model.config.target_count)
    loss = mse + 0.005 * output.dcl
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite training objective")
    diagnostic = gradient_audit(model, output, mse, targets) if audit else None
    metrics = {"mse": float(mse.detach()), "dcl": float(output.dcl.detach()),
               "loss": float(loss.detach())}
    if audit:
        metrics.update(mask_statistics(output))
    loss.backward()
    for group in optimizer.param_groups:
        parameters = [p for p in group["params"] if p.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
        metrics[group["name"] + "_gradient_norm"] = float(norm)
    optimizer.step()  # Both disjoint groups consume this same current backward.
    return metrics, diagnostic


def validate(model, arrays, timestamps, windows, seed, batch_size, draws):
    totals = {record: [0.0, 0] for record in ("train1", "train2")}
    for offset in range(0, len(windows), batch_size):
        subset = windows[offset:offset + batch_size]
        x, identities = batch_windows(arrays, timestamps, subset, model.config.seq_len)
        result = predict_windows(model, x, identities, seed, draws=draws, batch_size=batch_size)
        for (record, _), energy in zip(subset, result["energy"]):
            totals[record][0] += float(energy.astype(np.float64).sum())
            totals[record][1] += energy.size
    by_record = {record: total / count for record, (total, count) in totals.items()}
    # Equal-run weighting prevents one longer normal run dominating L selection.
    return float(np.mean(list(by_record.values()))), by_record


def train(args):
    out, root = Path(args.out), Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "resume.pt").exists() and not args.resume:
        raise FileExistsError("fit already exists; use --resume to continue its trajectory")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.access != "ordinary" and (args.input == "B" or args.mask != "frequency"):
        raise ValueError("frozen access factorial uses controller/copy and frequency masks")
    manifest, arrays, timestamps, input_hashes = normal_data(root, args.input)
    cfg = ModelConfig(seq_len=args.length, n_vars=len(COLUMNS_BY_VIEW[args.input]),
                      mask_mode=args.mask, access=args.access)
    source = source_hashes()
    contract = {"model_config": asdict(cfg), "input": args.input, "seed": args.seed,
                "batch_size": args.batch_size, "validation_every": args.validation_every,
                "validation_draws": args.validation_draws, "source_sha256": source,
                "data_manifest_sha256": sha256(root / "manifest.json"),
                "normal_input_sha256": input_hashes}
    contract = json.loads(json.dumps(contract))
    validation = validation_windows(manifest, args.length)
    validation_hash = hashlib.sha256(json.dumps(validation, separators=(",", ":")).encode()).hexdigest()
    model = initialize_model(cfg, args.seed, args.device)
    optimizer = make_optimizer(model)
    initial = state_digest(model)
    cursor = {"updates": 0, "epoch": 0, "offset": 0, "samples": 0,
              "order_target_chain_sha256": "0" * 64, "target_counts": [0] * cfg.target_count,
              "best_validation_mse": None, "best_update": None, "best_checkpoint": None}
    history = []
    accumulated_seconds = 0.0
    if args.resume:
        resume_path = Path(args.resume) if isinstance(args.resume, str) else out / "resume.pt"
        saved = torch.load(resume_path, map_location=args.device, weights_only=True)
        if saved["contract"] != contract:
            raise ValueError("resume source, data, or fit contract differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        cursor, history = saved["cursor"], saved["history"]
        initial = saved["initial_state_sha256"]
        accumulated_seconds = saved.get("elapsed_seconds", 0.0)
    if args.updates <= cursor["updates"]:
        raise ValueError("requested budget must exceed completed updates")
    write_json(out / "config.json", {**contract, "effective_model": cfg.receipt(),
                                     "columns": COLUMNS_BY_VIEW[args.input],
                                     "canonical_pairing": list(zip(COLUMNS_BY_VIEW[args.input], cfg.channel_ids)),
                                     "parameters": sum(p.numel() for p in model.parameters()),
                                     "initial_state_sha256": initial,
                                     "validation_window_sha256": validation_hash,
                                     "validation_aggregation": "equal-run mean of all fixed-window target MSEs",
                                     "optimizer": "synchronous Adam; backbone1e-4, mask1e-5; constant LR"})
    write_json(out / "validation_windows.json", [{"record": r, "start": s} for r, s in validation])
    write_json(out / "status.json", {"status": "RUNNING", "updates": cursor["updates"],
                                     "target_updates": args.updates, "hostname": socket.gethostname()})
    cycle = np.random.default_rng(stable_seed(args.seed, "target-cycle")).permutation(cfg.target_count)
    epoch, phase = epoch_windows(manifest, args.length, args.seed, cursor["epoch"])
    metrics_buffer = []
    begin = time.perf_counter()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    steps_path = out / "steps.jsonl"
    if args.resume and steps_path.exists():
        previous = steps_path.read_text().splitlines()
        kept = [line for line in previous if json.loads(line)["update"] <= cursor["updates"]]
        if len(kept) != len(previous):
            (out / f"replayed_step_log_{cursor['updates']:06d}.jsonl").write_text("\n".join(previous[len(kept):]) + "\n")
            steps_path.write_text("\n".join(kept) + "\n")
    log_stream = steps_path.open("a")
    try:
        while cursor["updates"] < args.updates:
            if cursor["offset"] >= len(epoch):
                cursor["epoch"] += 1
                cursor["offset"] = 0
                epoch, phase = epoch_windows(manifest, args.length, args.seed, cursor["epoch"])
            subset = epoch[cursor["offset"]:cursor["offset"] + args.batch_size]
            values, identities = batch_windows(arrays, timestamps, subset, args.length)
            if cfg.access == "ordinary":
                selected, view_ids = None, [-1] * len(subset)
            else:
                target_ids = cycle[np.arange(cursor["samples"], cursor["samples"] + len(subset)) % cfg.target_count]
                view_ids = target_ids.tolist()
                selected = torch.from_numpy(target_ids).to(args.device)
                counts = np.bincount(target_ids, minlength=cfg.target_count)
                cursor["target_counts"] = (np.array(cursor["target_counts"]) + counts).tolist()
            update = cursor["updates"] + 1
            noise = paired_gumbels(args.seed, identities, view_ids, update, stream="training",
                                   device=args.device, channel_ids=cfg.channel_ids)
            batch = torch.from_numpy(values).to(args.device)
            metrics, diagnostic = synchronous_step(model, optimizer, batch, selected, noise,
                stable_seed(args.seed, "dropout", update), audit=(update == 1 or update % args.validation_every == 0))
            batch_identity = {"epoch": cursor["epoch"], "phase": phase, "windows": identities,
                              "targets": view_ids, "update": update}
            chain = bytes.fromhex(cursor["order_target_chain_sha256"])
            cursor["order_target_chain_sha256"] = hashlib.sha256(
                chain + json.dumps(batch_identity, separators=(",", ":")).encode()).hexdigest()
            cursor["updates"] = update
            cursor["offset"] += len(subset)
            cursor["samples"] += len(subset)
            metrics_buffer.append(metrics)
            if diagnostic is not None:
                write_json(out / f"gradient_audit_{update:06d}.json", diagnostic)
            log_stream.write(json.dumps({"update": update, "epoch": cursor["epoch"], "phase": phase,
                                         "samples": cursor["samples"], **metrics}, allow_nan=False) + "\n")
            if update % args.validation_every == 0 or update == args.updates:
                log_stream.flush()
                validation_begin = time.perf_counter()
                value, by_record = validate(model, arrays, timestamps, validation, args.seed,
                                            args.batch_size, args.validation_draws)
                name = f"checkpoint_{update:06d}.pt"
                if cursor["best_validation_mse"] is None or value < cursor["best_validation_mse"]:
                    cursor.update(best_validation_mse=value, best_update=update, best_checkpoint=name)
                row = {"update": update, "epoch": cursor["epoch"], "samples": cursor["samples"],
                       "validation_mse": value, "validation_by_record": by_record,
                       "best_validation_mse": cursor["best_validation_mse"], "best_update": cursor["best_update"],
                       "train_mean": {key: float(np.mean([m[key] for m in metrics_buffer if key in m]))
                                      for key in sorted({key for m in metrics_buffer for key in m})},
                       "validation_seconds": time.perf_counter() - validation_begin,
                       "elapsed_seconds": accumulated_seconds + time.perf_counter() - begin}
                history.append(row)
                metadata = {"format": FORMAT, "model_config": asdict(cfg), "model": model.state_dict(),
                            "seed": args.seed, "input": args.input, "contract": contract,
                            "cursor": dict(cursor), "initial_state_sha256": initial,
                            "validation_window_sha256": validation_hash}
                save_checkpoint(out / name, metadata)
                save_checkpoint(out / "resume.pt", {**metadata, "optimizer": optimizer.state_dict(),
                    "history": history, "elapsed_seconds": row["elapsed_seconds"]})
                write_json(out / "history.json", history)
                write_json(out / "status.json", {"status": "RUNNING", "updates": update,
                    "target_updates": args.updates, "best_update": cursor["best_update"],
                    "best_validation_mse": cursor["best_validation_mse"]})
                metrics_buffer = []
                print(json.dumps(row, allow_nan=False), flush=True)
        fit = {"family": "mask" if cfg.access == "ordinary" else "access", "input": args.input,
               "mask": args.mask, "access": args.access, "seed": args.seed, "length": args.length,
               "updates": cursor["updates"], "samples": cursor["samples"],
               "best_update": cursor["best_update"], "best_validation_mse": cursor["best_validation_mse"],
               "best_checkpoint": cursor["best_checkpoint"], "final_checkpoint": name,
               "best_checkpoint_sha256": sha256(out / cursor["best_checkpoint"]),
               "final_checkpoint_sha256": sha256(out / name), "final_state_sha256": state_digest(model),
               "initial_state_sha256": initial, "order_target_chain_sha256": cursor["order_target_chain_sha256"],
               "target_counts": cursor["target_counts"], "parameters": sum(p.numel() for p in model.parameters()),
               "elapsed_seconds": accumulated_seconds + time.perf_counter() - begin,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None,
               "torch": torch.__version__, "python": platform.python_version(),
               "normal_only": True, "attack_arrays_read": False, "contract": contract}
        write_json(out / "fit.json", fit)
        write_json(out / "status.json", {"status": "COMPLETED", "updates": cursor["updates"],
                                         "best_update": cursor["best_update"]})
        return fit
    except Exception:
        write_json(out / "status.json", {"status": "FAILED", "updates": cursor["updates"],
                                         "traceback": traceback.format_exc()})
        raise
    finally:
        log_stream.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--input", choices=("B", "controller", "copy"), required=True)
    p.add_argument("--mask", choices=("frequency", "shared"), default="frequency")
    p.add_argument("--access", choices=("ordinary", "visible", "hidden"), default="ordinary")
    p.add_argument("--length", type=int, choices=(256, 512, 2048), required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--validation-every", type=int, default=200)
    p.add_argument("--validation-draws", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", nargs="?", const=True, default=False)
    return p


if __name__ == "__main__":
    arguments = parser().parse_args()
    if min(arguments.updates, arguments.batch_size, arguments.validation_every, arguments.validation_draws) < 1:
        raise ValueError("update, batch and validation settings must be positive")
    train(arguments)
