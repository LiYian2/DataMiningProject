"""Three real native epochs on synthetic normal inputs; no SWaT or test reads."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import calibration_common as c
from . import calibration_run as r
from . import calibration_v2 as v2


EPOCHS, TRAIN_BATCHES, VALIDATION_BATCHES = 3, 10, 1


def type_name(value):
    return type(value).__module__ + "." + type(value).__name__


def state_equal(saved, live):
    c.require(saved.keys() == live.keys(), "Saved tensor names differ")
    for key, value in saved.items():
        c.require(torch.equal(value.cpu(), live[key].detach().cpu()), "Saved state differs: " + key)


def adam_steps(optimizer):
    return sorted({int(state["step"].item()) for state in optimizer.state.values() if "step" in state})


def synthetic(config):
    length, batch, channels = config["seq_len"], config["batch_size"], config["c_in"]
    fit_end = length + TRAIN_BATCHES * batch - 1
    validation_start = fit_end + length - 1
    total = validation_start + length + VALIDATION_BATCHES * batch - 1
    values = np.random.default_rng(20261119).normal(size=(total, channels))
    # A constant normal channel also exercises fitted-scaler handling.
    values[:, -1] = 1.25
    frame = pd.DataFrame(values, columns=[f"normal_{i}" for i in range(channels)])
    return frame, [0, fit_end], [validation_start, total], hashlib.sha256(values.tobytes()).hexdigest()


def source_receipt(committed):
    source = c.source_freeze() if committed else dict(sha256=c.source_hashes(), committed=False)
    names = [Path(__file__).resolve(), Path(__file__).with_suffix(".md").resolve()]
    own = {str(p.relative_to(c.ROOT)): c.sha(p) for p in names}
    if committed:
        for name, digest in own.items():
            raw = subprocess.check_output(["git", "show", f"{source['commit']}:{name}"], cwd=c.ROOT)
            c.require(hashlib.sha256(raw).hexdigest() == digest, "Commit smoke source before GPU execution")
    return dict(calibration=source, smoke_sha256=own, recorder_patch=v2.recording_patch()[1])


def run(args):
    v2.install()
    from experiments.redesign20261118 import official
    from ts_benchmark.utils.random_utils import fix_random_seed
    folder = args.out.resolve()
    c.require(not folder.exists(), "Preserve earlier smoke output; choose a new directory")
    torch.set_num_threads(2)
    cpu = args.cpu_fixture
    c.require(cpu or (torch.cuda.is_available() and torch.cuda.device_count() == 1),
              "GPU smoke requires exactly one assigned CUDA device")
    job = None if cpu else c.wrapper_guard(args.job_name, "cuda")
    source = source_receipt(committed=not cpu)
    profile = c.config_for(args.profile)
    config = dict(profile, num_epochs=EPOCHS)
    if cpu:
        config.update(seq_len=16, batch_size=2, c_in=3, enc_in=3, dec_in=3, c_out=3,
                      d_model=4, cf_dim=4, d_ff=8, e_layers=1, n_heads=2, head_dim=2,
                      patch_size=4, patch_stride=4, inference_patch_size=4, inference_patch_stride=1)
    mode = "stable" if args.profile == "score" else "released"
    frame, fit_bounds, validation_bounds, input_sha = synthetic(config)
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    receipt = dict(status="RUNNING", scope="synthetic_normal_calibration_v2_training_smoke",
        fixture=True, cpu_geometry_fixture=cpu, formal_profile_geometry=not cpu,
        started_utc=c.utc(), profile=args.profile, sampler=mode, seed=args.seed, job=job, source=source,
        formal_config=profile, smoke_config=config, fit_bounds=fit_bounds, validation_bounds=validation_bounds,
        synthetic_input_sha256=input_sha, real_swat_values_read=False, test_inference=False,
        native_mask_period=1, formal_mask_period=100, epochs_budget=EPOCHS,
        actual_train_batches_per_epoch=TRAIN_BATCHES, actual_validation_batches_per_epoch=VALIDATION_BATCHES,
        claim="Actual native training/validation/selection/serialization path only; no full-run stability or quality claim",
        environment=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__,
            cuda=torch.version.cuda, hostname=platform.node(), threads=torch.get_num_threads(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            gpu=None if cpu else torch.cuda.get_device_name(0)))
    c.write(folder / "receipt.json", receipt)
    try:
        with ExitStack() as stack:
            if cpu:
                stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
                stack.enter_context(patch.object(torch.cuda, "get_rng_state_all", return_value=[]))
            fix_random_seed(args.seed)
            module = official.module_for(mode)
            native_fit = module.CATCH.detect_fit
            native_fit_source = inspect.getsource(native_fit)
            native_fit_bytecode = native_fit.__code__
            base_owner, base_model, base_stopping = module.CATCH, module.CATCHModel, module.EarlyStopping
            forwards, epochs, stopping, saves = [], [], [], []

            class ObservedModel(base_model):
                def __init__(self, cfg):
                    super().__init__(cfg)
                    self.register_forward_pre_hook(lambda model, inputs: forwards.append(
                        dict(training=bool(model.training), shape=list(inputs[0].shape))))

            original_validate = base_owner.detect_validate
            def observed_validate(owner, loader, criterion):
                result = original_validate(owner, loader, criterion)
                row = dict(epoch=len(epochs)+1, native_validation_type=type_name(result),
                    validation_mse=float(result), main_adam_steps=adam_steps(owner.optimizer),
                    mask_adam_steps=adam_steps(owner.optimizerM),
                    main_lr=float(owner.optimizer.param_groups[0]["lr"]),
                    mask_lr=float(owner.optimizerM.param_groups[0]["lr"]),
                    parameter_count=sum(p.numel() for p in owner.model.parameters()),
                    parameters_finite=r.tensor_state_finite(owner.model.state_dict()))
                c.require(row["parameters_finite"], "Nonfinite parameters at a smoke epoch")
                epochs.append(row)
                return result

            class ObservedStopping(base_stopping):
                def __call__(self, val_loss, model):
                    before = type_name(self.best_score)
                    super().__call__(val_loss, model)
                    stopping.append(dict(epoch=len(stopping)+1, input_type=type_name(val_loss),
                        best_score_before_type=before, best_score_after_type=type_name(self.best_score),
                        best_mse=float(self.val_loss_min)))
                def save_checkpoint(self, val_loss, model):
                    super().save_checkpoint(val_loss, model)
                    saves.append(dict(epoch=len(epochs), validation_mse=float(val_loss)))

            stack.enter_context(patch.object(base_owner, "detect_validate", observed_validate))
            for name, value in (("CATCHModel", ObservedModel), ("EarlyStopping", ObservedStopping)):
                stack.enter_context(patch.object(module, name, value))
            c.require(module.CATCH.detect_fit is native_fit and native_fit.__code__ is native_fit_bytecode
                      and native_fit.__globals__["CATCHModel"] is ObservedModel,
                      "Actual native detect_fit or constructor binding changed")
            if not cpu:
                torch.cuda.reset_peak_memory_stats()
            model, info = r.train_model(module, config, frame, folder, fit_bounds, validation_bounds)
            c.require(info["config"] == config and info["epochs"] == 3 and info["updates"] == 30,
                      "Wrong effective configuration or incomplete three-epoch smoke")
            c.require(info["train_batches_per_epoch"] == 10 and info["validation_batches"] == 1,
                      "Native loader must contain exactly ten/one true batches")
            expected_shape = [config["batch_size"], config["seq_len"], config["c_in"]]
            c.require(len(forwards) == 33 and all(row["shape"] == expected_shape for row in forwards)
                      and [row["training"] for row in forwards] == ([True]*10+[False])*3,
                      "Real forward geometry/count/mode differs")
            expected_sampler = "stable_forward" if mode == "stable" else "forward"
            c.require(model.model.mask_generator.forward.__func__.__name__ == expected_sampler,
                      "Actual constructed model bypassed selected sampler")
            for i, row in enumerate(epochs, 1):
                c.require(row["main_adam_steps"] == [i*10] and row["mask_adam_steps"] == [i*10-1],
                          "Native accumulated-gradient optimizer trajectory was bypassed")
            history = c.read(folder / "history.json")
            lines = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines()]
            c.require(history == lines and len(lines) == len(stopping) == 3,
                      "Second/third epoch JSON recording or actual stopper missing")
            c.require(all(type(row["selected"]) is bool and type(row["early_stop"]) is bool
                          and np.isfinite(row["validation_mse"]) and np.isfinite(row["best_mse"])
                          for row in lines), "Recorded bool/finite contract failed")
            c.require(all(row["native_validation_type"] == "numpy.float32" for row in epochs)
                      and all(row["best_score_before_type"] == "numpy.float32" for row in stopping[1:]),
                      "Actual NumPy-scalar multi-epoch branch was not exercised")
            c.require([row["epoch"] for row in saves] == [row["epoch"] for row in lines if row["selected"]],
                      "Actual native save_checkpoint and selected rows disagree")
            best_epoch = max(row["epoch"] for row in lines
                             if row["validation_mse"] == min(x["validation_mse"] for x in lines))
            c.require(info["best_epoch"] == best_epoch == lines[-1]["best_epoch"], "Last-min native selection changed")
            for name, live in (("best", model.early_stopping.check_point), ("terminal", model.model.state_dict())):
                saved = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
                c.require(r.tensor_state_finite(saved), "Nonfinite saved " + name)
                state_equal(saved, live)
                del saved
            rng = torch.load(folder / "post_training_rng.pt", map_location="cpu", weights_only=True)
            live_rng = r.rng_state()
            c.require(torch.equal(rng["cpu"], live_rng["cpu"]) and len(rng["cuda"]) == len(live_rng["cuda"])
                      and all(torch.equal(a,b) for a,b in zip(rng["cuda"],live_rng["cuda"])),
                      "Post-training saved RNG differs from actual state")
            np.testing.assert_allclose(model.scaler.mean_, frame.iloc[fit_bounds[0]:fit_bounds[1]].mean().to_numpy(),
                                       rtol=0, atol=1e-14)
            c.write(folder / "observations.json", dict(epochs=epochs, stopping_calls=stopping,
                native_save_calls=saves, forwards=forwards, fit_info=info,
                native_fit_source_sha256=hashlib.sha256(native_fit_source.encode()).hexdigest(),
                actual_model_class=type(model.model).__name__, actual_stopper_mro=[x.__name__ for x in type(model.early_stopping).__mro__],
                sampler_forward=expected_sampler, best_and_terminal_exact=True, saved_rng_exact=True,
                validation_rows_json_finite=True, native_numpy_scalar_branches_exercised=3,
                no_native_loader_or_loop_patch=True))
            receipt.update(status="COMPLETED", ended_utc=c.utc(), seconds=time.perf_counter()-started,
                actual_epochs=3, actual_model_updates=30, native_mask_step_calls=30,
                nonempty_mask_adam_updates=29, validation_rows=3, best_epoch=best_epoch,
                best_validation_mse=info["best_validation_mse"], parameter_count=info["parameter_count"],
                peak_gpu_bytes=0 if cpu else torch.cuda.max_memory_allocated())
    except BaseException as exc:
        receipt.update(status="FAILED", ended_utc=c.utc(), seconds=time.perf_counter()-started,
                       error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt["output_sha256"] = c.outputs(folder)
        c.write(folder / "receipt.json", receipt)
    return dict(receipt=c.descriptor(folder / "receipt.json"), status=receipt["status"],
                profile=args.profile, mode=mode, epochs=receipt["actual_epochs"],
                updates=receipt["actual_model_updates"], seconds=receipt["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("score", "label"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job-name")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--threads", type=int, choices=(2,), default=2)
    parser.add_argument("--cpu-fixture", action="store_true", help="Tiny geometry; never counts as formal-shape GPU acceptance")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
