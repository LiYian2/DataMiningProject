"""Normal synthetic fixtures and optional exact-label GPU shape preflight."""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import time
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import bridge_core as core
from . import bridge_runtime as runtime


def native():
    core.official()
    return core.importlib.import_module("ts_benchmark.baselines.catch.CATCH")


def tiny_config():
    return dict(seq_len=16, patch_size=4, patch_stride=4, batch_size=8,
                d_model=2, cf_dim=4, d_ff=8, e_layers=1, n_heads=2, head_dim=2,
                num_epochs=2, patience=3, dropout=.2, head_dropout=.1)


def compare_trees(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare_trees(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare_trees(x, y)
    else:
        assert a == b


def native_loop_checks():
    module = native()
    from ts_benchmark.utils.random_utils import fix_random_seed
    data = pd.DataFrame(np.random.default_rng(443).normal(size=(336, 3)), columns=list("abc"))
    def run(attention=None, update="released"):
        fix_random_seed(147)
        model = module.CATCH(**tiny_config())
        audit = runtime.TrainingAudit(update)
        with redirect_stdout(io.StringIO()):
            if attention:
                with runtime.patched_native(module, attention, update, "released", audit):
                    model.detect_fit(data, None)
            else:
                model.detect_fit(data, None)
        return model, audit, torch.get_rng_state().clone()
    base, _, base_rng = run()
    instrumented, released, actual_rng = run("released")
    assert type(instrumented.model).__name__ == "BridgeModel"
    assert released.global_bindings["checked_constructor"] is True
    compare_trees(base.model.state_dict(), instrumented.model.state_dict())
    compare_trees(base.optimizer.state_dict(), instrumented.optimizer.state_dict())
    compare_trees(base.optimizerM.state_dict(), instrumented.optimizerM.state_dict())
    compare_trees(base.early_stopping.check_point, instrumented.early_stopping.check_point)
    assert torch.equal(base_rng, actual_rng)
    for a, b in zip(base.model.mask_generator.parameters(), instrumented.model.mask_generator.parameters()):
        compare_trees(a.grad, b.grad)
    assert released.k == 3 and released.model_updates == 64 and released.mask_updates == 20
    current_model, current, _ = run("released", "current")
    assert current.model_updates == 64 and current.mask_updates == 22
    assert current.epochs[0]["epoch_mask_updates"] == current.epochs[1]["epoch_mask_updates"] == 11
    # Native epoch boundary at32 does not trigger a new mask step. Next starts at33.
    starts = [x["model_updates"] for x in current.trace if x["event"] == "current_mask_step"]
    assert starts == list(range(0, 64, 3))
    assert all(p.grad is None for p in current_model.model.mask_generator.parameters())
    assert all(np.isfinite(r["validation"]) for r in current.epochs)
    strict, strict_audit, _ = run("strict", "current")
    assert strict_audit.model_updates == 64 and strict_audit.mask_updates == 22
    assert all(torch.isfinite(p).all() for p in strict.model.parameters())
    return dict(native_released_weights_optimizers_best_rng_and_pending_mask_gradients_bitwise_equal=True,
                model_steps=64, native_mask_steps=20, current_mask_steps=22,
                global_cycle_starts=starts, strict_current_two_epoch_fit_finite=True,
                effective_rates=[dict(main=x["main_learning_rate"], mask=x["mask_learning_rate"])
                                 for x in released.epochs])


def strict_checks():
    module = native()
    from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention
    layer = c_Attention(4, heads=2, dim_head=2, dropout=0).double().eval()
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    ones = torch.ones(2, 3, 3, dtype=torch.float64)
    expected = layer(x, ones)
    actual = runtime.strict_forward(layer, x, ones)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)
    q = torch.tensor([[[[1., 2.], [2., 1.], [1., 1.]]]], dtype=torch.float64)
    k = torch.tensor([[[[2., 1.], [1., 3.], [3., 2.]]]], dtype=torch.float64)
    scores = q @ k.transpose(-1, -2)
    logits = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
    hard = torch.tensor([[[1., 1., 0.], [0., 1., 1.], [1., 0., 1.]]], dtype=torch.float64)
    soft = (2 * logits).sigmoid()
    diagonal = torch.eye(3, dtype=torch.bool)
    mask = (hard + soft - soft.detach()).masked_fill(diagonal, 1)
    weights = runtime.strict_weights(scores / 2**.5, mask)
    assert torch.count_nonzero(weights.masked_select(hard.unsqueeze(1) == 0)) == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 1, 3, dtype=torch.float64))
    rec = ((weights @ torch.tensor([1., 5., 12.], dtype=torch.float64))**2).mean()
    norm = q.norm(dim=-1, keepdim=True) @ k.norm(dim=-1, keepdim=True).transpose(-1, -2)
    dcl = layer.dynamicalContranstiveLoss(scores, mask, norm)
    groups = {}
    for name, loss in (("reconstruction", rec), ("dcl", dcl)):
        g = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        assert torch.isfinite(g).all() and not g.diagonal(dim1=-2, dim2=-1).count_nonzero()
        closed, opened = g[hard == 0], g[(hard == 1) & ~diagonal]
        assert closed.abs().sum() > 0 and opened.abs().sum() > 0
        groups[name] = dict(closed_norm=float(closed.norm()), open_norm=float(opened.norm()), self_norm=0.)
    extreme = torch.tensor([[[[80., -80., 0.], [0., 80., -80.], [-80., 0., 80.]]]], dtype=torch.float64)
    assert torch.isfinite(runtime.strict_weights(extreme, hard)).all()
    try:
        runtime.strict_weights(torch.tensor([[[[-1e4, 1e4], [1e4, -1e4]]]]), torch.eye(2)[None])
    except runtime.StrictAttentionNonfinite:
        pass
    else:
        raise AssertionError("underflow returned silently invalid weights")
    return dict(all_open_native_output_attention_dcl_equal=True, blocked_exact_zero=True,
                separate_gradients=groups, underflow_rejected_without_silent_method_change=True)


def phase_isolation():
    module = native()
    cfg = dict(tiny_config(), c_in=3)
    def owner():
        model = module.CATCH(**cfg)
        model.model = module.CATCHModel(model.config)
        main = [p for n, p in model.model.named_parameters() if "mask_generator" not in n]
        model.optimizer = torch.optim.Adam(main, lr=1e-4)
        model.optimizerM = torch.optim.Adam(model.model.mask_generator.parameters(), lr=1e-5)
        return model
    torch.manual_seed(994)
    actual = owner()
    expected = copy.deepcopy(actual)
    x = torch.randn(8, 16, 3)
    initial = copy.deepcopy(actual.model.state_dict())
    for obj in (actual, expected):
        for p in obj.model.parameters():
            p.grad = torch.ones_like(p) * 997  # Deliberately stale gradients must be cleared.
    torch.manual_seed(997)
    runtime.current_mask_step(actual, x)
    actual_rng = torch.get_rng_state().clone()
    torch.manual_seed(997)
    for n, p in expected.model.named_parameters():
        p.requires_grad_("mask_generator" in n)
        p.grad = None
    expected.optimizerM.zero_grad()
    runtime.total_loss(expected, x).backward()
    expected.optimizerM.step()
    assert torch.equal(actual_rng, torch.get_rng_state())
    compare_trees(actual.model.state_dict(), expected.model.state_dict())
    compare_trees(actual.optimizerM.state_dict(), expected.optimizerM.state_dict())
    for name, value in actual.model.state_dict().items():
        if "mask_generator" not in name:
            assert torch.equal(value, initial[name])
    mask_before = copy.deepcopy(actual.model.mask_generator.state_dict())
    actual.optimizer.zero_grad()
    runtime.total_loss(actual, x).backward()
    actual.optimizer.step()
    compare_trees(mask_before, actual.model.mask_generator.state_dict())
    assert all(p.grad is None for p in actual.model.mask_generator.parameters())
    return dict(mask_step_matches_fresh_current_batch_reference=True, stale_gradients_discarded=True,
                backbone_fixed_during_mask_step=True, mask_fixed_during_backbone_step=True)


def identity_checks():
    rows = core.identities()
    core.validate_identities(rows)
    assert sum(r["reused"] for r in rows) == 3 and len(rows) == 12
    for invalid in (rows[:-1], rows + rows[:1], [dict(r, seed=2022) for r in rows]):
        try:
            core.validate_identities(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid identity set accepted")
    return dict(four_cells_three_seeds=True, nine_new_three_reuse=True,
                missing_duplicate_relabelled_seed_rejected=True)


def constructor_and_fallback_checks():
    module = native()
    from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator
    data = pd.DataFrame(np.random.default_rng(111).normal(size=(336,3)), columns=list("abc"))
    def nonfinite_sampler(self, values):
        return torch.full((values.shape[0],self.n_vars,self.n_vars), float("nan"),device=values.device)
    original_stopping = module.EarlyStopping
    from experiments.swat import stable_mask
    temporary = tempfile.TemporaryDirectory(prefix="bridge-constructor-check-")
    checkpoint = Path(temporary.name)/"actual-recorded-checkpoint.pt"
    stopping_calls = []
    class RecordedStoppingFixture(original_stopping):
        def __call__(self, value, model):
            stopping_calls.append(float(value))
            return super().__call__(value,model)
        def save_checkpoint(self, value, model):
            super().save_checkpoint(value,model)
            torch.save(self.check_point,checkpoint)
    with patch.object(module, "EarlyStopping", RecordedStoppingFixture), \
            patch.object(channel_mask_generator, "forward", nonfinite_sampler), \
            patch.object(stable_mask, "install_stable_mask", wraps=stable_mask.install_stable_mask) as installed:
        audit = runtime.TrainingAudit("current")
        with redirect_stdout(io.StringIO()):
            torch.manual_seed(111)
            with runtime.patched_native(module, "strict", "current", "released", audit):
                owner = module.CATCH(**tiny_config())
                try:
                    owner.detect_fit(data,None)
                except runtime.MaskSamplerNonfinite:
                    assert type(owner.model).__name__ == "BridgeModel"
                    assert not stopping_calls
                else:
                    raise AssertionError("real detect_fit bypassed its checked constructor")
            stable_audit = runtime.TrainingAudit("current")
            torch.manual_seed(113)
            with runtime.patched_native(module, "strict", "current", "stable", stable_audit):
                stable = module.CATCH(**tiny_config())
                stable.detect_fit(data,None)
                assert type(stable.model).__name__ == "BridgeModel"
                assert "RecordedStoppingFixture" in stable_audit.global_bindings["early_stopping"]
                assert len(stopping_calls) == 2
                assert stable_audit.model_updates == 64
                assert all(torch.isfinite(p).all() for p in stable.model.parameters())
                assert installed.call_count == 1 and checkpoint.is_file()
                compare_trees(torch.load(checkpoint,weights_only=True), stable.early_stopping.check_point)
    temporary.cleanup()
    assert module.EarlyStopping is original_stopping
    return dict(real_detect_fit_constructs_checked_model=True,
                injected_native_sampler_nonfinite_rejected_as_MaskSamplerNonfinite=True,
                stable_sampler_override_completes_two_normal_epochs=True,
                caller_recorded_stopping_binding_exercised_twice=True,
                recorded_best_checkpoint_written_and_exact=True, stable_installed_exactly_once=True,
                all_used_native_globals_identity_checked=True, process_patches_restored=True)


def wrapper_checks():
    import os
    identity = "label-strict-current-2021"
    child = ["python", "-m", "experiments.swat20261118.bridge_core", "fit", "--id", identity]
    env = {k:"2" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    env["CUDA_VISIBLE_DEVICES"] = "0"
    for prefix in (["python", "-m", "experiments.redesign20261118.job"], ["python", "/repo/job.py"]):
        parent = prefix + ["--name", "fixture", "--gpu", "0", "--threads", "2", "--"] + child
        receipt = dict(status="RUNNING", pid=919, name="fixture", threads=2, gpu="0",
                       cuda_visible_devices="0", command=child)
        def read_bytes(path):
            return b"\0".join(x.encode() for x in (child if str(path) == "/proc/self/cmdline" else parent))
        with patch.dict(os.environ, env), patch("os.getppid", return_value=919), \
                patch.object(Path, "read_bytes", read_bytes), patch.object(core, "read", return_value=receipt):
            assert core.job_parent(identity)["name"] == "fixture"
            for key, bad in (("pid", 918), ("gpu", "cpu"), ("threads", 4), ("command", child[:-1])):
                prior = receipt[key]
                receipt[key] = bad
                try:
                    core.job_parent(identity)
                except ValueError:
                    pass
                else:
                    raise AssertionError("forged wrapper receipt accepted")
                receipt[key] = prior
    return dict(script_and_module_parent_forms_accepted=True, receipt_pid_gpu_threads_argv_verified=True)


def gpu_smoke():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    module = native()
    config, _ = core.official().configuration("label")
    config.update(c_in=51)
    rows = []
    for attention, update in (("strict", "released"), ("released", "current"), ("strict", "current")):
        audit = runtime.TrainingAudit(update)
        torch.manual_seed(2021)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with runtime.patched_native(module, attention, update, "released", audit):
            obj = module.CATCH(**config)
            obj.model = module.CATCHModel(obj.config).cuda()
            main = [p for n, p in obj.model.named_parameters() if "mask_generator" not in n]
            obj.optimizer = torch.optim.Adam(main, lr=config["lr"])
            obj.optimizerM = torch.optim.Adam(obj.model.mask_generator.parameters(), lr=config["Mlr"])
            schedules = [torch.optim.lr_scheduler.OneCycleLR(optimizer=opt, steps_per_epoch=6185,
                         pct_start=obj.config.pct_start, epochs=5, max_lr=rate)
                         for opt, rate in ((obj.optimizer, config["lr"]), (obj.optimizerM, config["Mlr"]))]
            values = torch.randn(64, 192, 51, device="cuda")
            for step in range(2):
                obj.optimizer.zero_grad()
                if update == "current":
                    runtime.current_mask_step(obj, values)
                loss = runtime.total_loss(obj, values)
                loss.backward()
                obj.optimizer.step()
                if update == "released":
                    # Populate native mask-Adam state to measure both optimizer allocations.
                    obj.optimizerM.step()
                    obj.optimizerM.zero_grad()
            obj.early_stopping = module.EarlyStopping()
            obj.early_stopping(float(loss.detach()), obj.model)
            torch.cuda.synchronize()
            assert torch.isfinite(loss)
            rows.append(dict(attention=attention, update=update, finite=True,
                seconds=time.perf_counter()-started, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                parameter_count=sum(p.numel() for p in obj.model.parameters())))
            del obj, values, loss, main, schedules
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return dict(gpu=torch.cuda.get_device_name(0), synthetic_normal_only=True, batch_size=64,
                full_native_label_config=True, rows=rows, timing_is_smoke_not_cost_benchmark=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cpu":
        with patch("torch.cuda.is_available", return_value=False):
            checks = dict(identities=identity_checks(), wrapper=wrapper_checks(), constructor=constructor_and_fallback_checks(), strict=strict_checks(),
                          phases=phase_isolation(), native_loop=native_loop_checks())
    else:
        checks = dict(gpu=gpu_smoke())
    result = dict(status="PASSED", device=args.device, checks=checks,
                  source_sha256=core.sources(), check_sha256=core.sha(__file__),
                  torch=torch.__version__, real_data_read=False, real_fit=False,
                  test_forward=False, threads=torch.get_num_threads())
    if args.out:
        core.write(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
