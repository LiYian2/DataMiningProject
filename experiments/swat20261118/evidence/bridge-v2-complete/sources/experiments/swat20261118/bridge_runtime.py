"""Process-local SWaT bridge: two explicit interventions on the frozen native code.

No on-disk CATCH edits. The released attention, DCL, sampler (unless it fails),
loaders, optimizers, schedulers, validation, and detector remain native.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import time
from types import MethodType

import torch


class MaskSamplerNonfinite(FloatingPointError):
    """Only this observed failure permits the predeclared stable-sampler restart."""


class StrictAttentionNonfinite(FloatingPointError):
    pass


def strict_weights(scores, mask):
    """R3 surrogate: softmax(scaled scores) * M_ST, then row renormalization.

    No detached exclusion, epsilon, clipping, or change to the DCL denominator.
    Underflow is an explicit failure, never an all-zero attention row.
    """
    weights = scores.softmax(-1) * mask.unsqueeze(1)
    denominator = weights.sum(-1, keepdim=True)
    if not bool(torch.isfinite(denominator).all() and (denominator > 0).all()):
        raise StrictAttentionNonfinite("strict softmax-times-mask denominator is nonfinite or zero")
    return weights / denominator


def strict_forward(self, x, attn_mask=None):
    # Reshaping is the native einops layout, with exactly the native Q/K scaling.
    b, n, _ = x.shape
    def split(value):
        return value.reshape(b, n, self.heads, self.dim_head).transpose(1, 2)
    q, k, v = [split(layer(x)) for layer in (self.to_q, self.to_k, self.to_v)]
    scores = torch.einsum("b h i d, b h j d -> b h i j", q, k)
    q_norm, k_norm = q.norm(dim=-1, keepdim=True), k.norm(dim=-1, keepdim=True)
    norm = torch.einsum("bhid,bhjd->bhij", q_norm, k_norm)
    dcl = None
    if attn_mask is None:
        attention = self.attend(scores * (1 / self.d_k))
    else:
        dcl = self.dynamicalContranstiveLoss(scores, attn_mask, norm)
        attention = strict_weights(scores * (1 / self.d_k), attn_mask)
    out = torch.einsum("b h i j, b h j d -> b h i d", attention, v)
    out = out.transpose(1, 2).reshape(b, n, self.heads * self.dim_head)
    return self.to_out(out), attention, dcl


def digest_state(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(value.dtype), list(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def total_loss(owner, values):
    output, complex_output, dcl = owner.model(values)
    rec = owner.criterion(output, values)
    normalized = owner.model.revin_layer(values, "transform")
    auxiliary = owner.auxi_loss(complex_output, normalized)
    return rec + owner.config.dc_lambda * dcl + owner.config.auxi_lambda * auxiliary


def current_mask_step(owner, values):
    """One fresh mask-only update at current parameters; no retained graph."""
    main = [p for n, p in owner.model.named_parameters() if "mask_generator" not in n]
    mask = list(owner.model.mask_generator.parameters())
    for p in main:
        p.requires_grad_(False)
    for p in mask:
        p.requires_grad_(True)
    owner.optimizer.zero_grad()
    owner.optimizerM.zero_grad()
    try:
        loss = total_loss(owner, values)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite current mask-only objective")
        loss.backward()
        if any(p.grad is not None for p in main):
            raise AssertionError("backbone received gradient during mask-only phase")
        gradients = [p.grad for p in mask if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise FloatingPointError("missing or nonfinite current mask gradient")
        owner.optimizerM.step()
        return float(loss.detach())
    finally:
        owner.optimizerM.zero_grad()
        for p in main:
            p.requires_grad_(True)
        for p in mask:
            p.requires_grad_(False)


class TrainingAudit:
    """Observe without consuming RNG; one order digest and record per epoch."""
    def __init__(self, update, out=None):
        self.update = update
        self.out = Path(out) if out else None
        self.model_updates = 0
        self.mask_updates = 0
        self.mask_forward_seconds = 0.0
        self.validation_seconds = 0.0
        self.epochs = []
        self.order = None
        self.k = None
        self.trace = []  # All mask steps plus boundary model steps, never outcome-selected.

    def event(self, name, **fields):
        if name != "model_step" or self.model_updates <= 2 or self.model_updates % 100 in (0, 1):
            self.trace.append(dict(event=name, model_updates=self.model_updates,
                                   mask_updates=self.mask_updates, epoch=self.epoch + 1,
                                   batch=self.batch + 1, **fields))

    def epoch_start(self, owner, epoch, train_steps, k):
        if k < 1:
            raise ValueError("native loader has zero mask period; only >=10 batches are admissible")
        if self.k is None:
            self.k = k
            self.initial_state_sha256 = digest_state(owner.model)
            self.parameters = sum(p.numel() for p in owner.model.parameters())
        if k != self.k:
            raise AssertionError("mask period changed within one fit")
        self.order = hashlib.sha256()
        self.epoch = epoch
        self.epoch_start_time = time.perf_counter()
        self.epoch_model_start, self.epoch_mask_start = self.model_updates, self.mask_updates
        self.train_steps = train_steps
        self.batch = -1
        self.main_lr = owner.optimizer.param_groups[0]["lr"]
        self.mask_lr = owner.optimizerM.param_groups[0]["lr"]

    def batch_input(self, values):
        # Already resident CPU batch, prior to the native .float().to(device).
        self.batch += 1
        self.order.update(values.detach().contiguous().numpy().tobytes())

    def before_forward(self, owner, values):
        if self.update == "current" and self.model_updates % self.k == 0:
            tick = time.perf_counter()
            loss = current_mask_step(owner, values)
            self.mask_forward_seconds += time.perf_counter() - tick
            self.mask_updates += 1
            self.event("current_mask_step", objective=loss)
        if self.update == "current":
            for p in owner.model.mask_generator.parameters():
                p.requires_grad_(False)

    def released_step(self, owner):
        # Same position and calls as the native loop, before current backward.
        owner.optimizerM.step()
        owner.optimizerM.zero_grad()
        self.mask_updates += 1
        self.event("released_accumulated_mask_step_before_backward")

    def after_main(self, owner, loss):
        # Native .item() already synchronizes the loss earlier in every iteration.
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError("nonfinite native model objective")
        if self.update == "current" and any(p.grad is not None for p in owner.model.mask_generator.parameters()):
            raise AssertionError("mask received gradient during model-only phase")
        self.model_updates += 1
        self.event("model_step")

    def validated(self, value, seconds):
        self.validation_seconds += seconds
        row = dict(epoch=self.epoch + 1, validation=float(value),
                   model_updates=self.model_updates, mask_updates=self.mask_updates,
                   epoch_model_updates=self.model_updates - self.epoch_model_start,
                   epoch_mask_updates=self.mask_updates - self.epoch_mask_start,
                   input_order_sha256=self.order.hexdigest(), batches=self.train_steps,
                   main_learning_rate=self.main_lr, mask_learning_rate=self.mask_lr,
                   validation_seconds=seconds, epoch_seconds=time.perf_counter()-self.epoch_start_time)
        self.epochs.append(row)
        if self.out:
            with (self.out / "history.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")

    def summary(self):
        return dict(model_updates=self.model_updates, mask_updates=self.mask_updates, period=self.k,
                    extra_mask_forward_backward_seconds=self.mask_forward_seconds,
                    validation_seconds=self.validation_seconds, epochs=self.epochs,
                    initial_state_sha256=self.initial_state_sha256, parameters=self.parameters,
                    global_bindings=self.global_bindings,
                    phase_trace=self.trace,
                    zero_grad_calls=dict(backbone=self.model_updates + (self.mask_updates if self.update == "current" else 0),
                                         mask=self.mask_updates * (2 if self.update == "current" else 1)),
                    current_cycle_crosses_epoch_boundaries=True,
                    current_final_partial_cycle_model_updates=self.model_updates % self.k,
                    released_epoch_local_period_and_cross_epoch_gradient_carry=True)


def instrumented_fit(native, update):
    """Exact-match source anchors fail closed if the vendored native loop changes."""
    source = textwrap.dedent(inspect.getsource(native))
    substitutions = [
        ("        step = min(int(len(self.train_data_loader) / 10), 100)\n",
         "        step = min(int(len(self.train_data_loader) / 10), 100)\n"
         "        self._bridge.epoch_start(self, epoch, train_steps, step)\n"),
        ("            input = input.float().to(self.device)\n",
         "            self._bridge.batch_input(input)\n"
         "            input = input.float().to(self.device)\n"
         "            self._bridge.before_forward(self, input)\n"),
        ("            if (i + 1) % step == 0:\n"
         "                self.optimizerM.step()\n"
         "                self.optimizerM.zero_grad()\n",
         ("            if (i + 1) % step == 0:\n"
          "                self._bridge.released_step(self)\n") if update == "released" else ""),
        ("            self.optimizer.step()\n",
         "            self.optimizer.step()\n"
         "            self._bridge.after_main(self, loss)\n"),
    ]
    for old, new in substitutions:
        if source.count(old) != 1:
            raise RuntimeError("native detect_fit anchor is no longer unique")
        source = source.replace(old, new)
    namespace = dict(native.__globals__)
    exec(compile(source, "<frozen-bridge-detect-fit>", "exec"), namespace)
    return namespace[native.__name__], source


@contextmanager
def patched_native(module, attention, update, sampler, audit):
    """Restore all process patches on exit; native source files never change."""
    from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention
    native_model, native_fit, native_validate = module.CATCHModel, module.CATCH.detect_fit, module.CATCH.detect_validate
    native_attention = c_Attention.forward
    fit_method, source = instrumented_fit(native_fit, update)

    class BridgeModel(native_model):
        def __init__(self, config):
            super().__init__(config)
            if sampler == "stable":
                from experiments.swat.stable_mask import install_stable_mask
                install_stable_mask(self.mask_generator)
            sampler_forward = self.mask_generator.forward
            def checked_mask(values):
                mask = sampler_forward(values)
                if not bool(torch.isfinite(mask).all()):
                    raise MaskSamplerNonfinite("published two-logit sampler returned nonfinite mask")
                return mask
            self.mask_generator.forward = checked_mask
        def forward(self, values):
            result = super().forward(values)
            if not all(bool(torch.isfinite(v).all()) for v in result):
                raise FloatingPointError("nonfinite bridge forward; preserve this failed attempt")
            return result

    def detect_fit(owner, train, test):
        owner._bridge = audit
        return fit_method(owner, train, test)

    def detect_validate(owner, loader, criterion):
        started = time.perf_counter()
        value = native_validate(owner, loader, criterion)
        if not bool(torch.isfinite(torch.as_tensor(value))):
            raise FloatingPointError("nonfinite normal validation loss")
        audit.validated(value, time.perf_counter() - started)
        return value

    try:
        module.CATCHModel = BridgeModel
        module.CATCH.detect_fit = detect_fit
        module.CATCH.detect_validate = detect_validate
        if attention == "strict":
            c_Attention.forward = strict_forward
        # The compiled function owns a COPY of native globals. Bind its constructor
        # explicitly after installing BridgeModel; changing module.CATCHModel alone
        # would not alter that copied dictionary. Other globals, including the
        # caller's RecordedStopping class, must remain the active native bindings.
        fit_method.__globals__["CATCHModel"] = BridgeModel
        used_globals = sorted(name for name in fit_method.__code__.co_names if name in native_fit.__globals__)
        for name in used_globals:
            if fit_method.__globals__[name] is not native_fit.__globals__[name]:
                raise RuntimeError(f"compiled detect_fit global is stale: {name}")
        audit.global_bindings = dict(checked_constructor=fit_method.__globals__["CATCHModel"] is BridgeModel,
                                    early_stopping=fit_method.__globals__["EarlyStopping"].__qualname__,
                                    current_native_globals=used_globals)
        yield source
    finally:
        module.CATCHModel, module.CATCH.detect_fit, module.CATCH.detect_validate = native_model, native_fit, native_validate
        c_Attention.forward = native_attention
