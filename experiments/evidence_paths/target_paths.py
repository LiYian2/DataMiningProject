"""Selected-channel content/statistics controls for the matched CATCH pilot.

Inputs already use the common fit-only StandardScaler. ``fixed`` therefore uses
mean 0 and standard deviation 1 for the selected channel, leaving every other
channel's ordinary RevIN statistics unchanged. ``hidden`` zeros that channel
after normalization and before the CATCH FFT. No learned parameters are added.

This excludes one channel, not its measurement source: an unmasked context signal
may contain a copy or a derived function of that channel. RevIN statistics use
``detach``, so an autograd zero cannot establish value independence. The optional
translation probe below compares actual forward values with paired random draws.
"""
from types import MethodType

import torch
import torch.nn.functional as F


def _target_indices(selected_target, batch_size=None, channels=None):
    index = torch.as_tensor(selected_target)
    integer_types = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    if index.ndim != 1 or index.dtype not in integer_types or index.numel() == 0:
        raise ValueError('selected_target must be a nonempty 1-D integer tensor')
    if batch_size is not None and len(index) != batch_size:
        raise ValueError('one selected target is required for every batch item')
    upper = 15 if channels is None else min(15, channels)
    if bool(((index < 0) | (index >= upper)).any()):
        raise ValueError('selected targets must be in the fixed first 15 channels')
    return index.detach().to(dtype=torch.long)


class TargetPaths:
    """Runtime-only RevIN method hook; parameters and state_dict stay unchanged."""

    def __init__(self, model, content, stats):
        if content not in ('visible', 'hidden') or stats not in ('own', 'fixed'):
            raise ValueError('content=visible/hidden; stats=own/fixed')
        layer = model.revin_layer
        if layer.affine or layer.subtract_last:
            raise ValueError('this pilot requires non-affine, mean-centered RevIN')
        if hasattr(layer, '_target_path_control'):
            raise ValueError('a target-path hook is already installed')
        self.layer = layer
        self.content = content
        self.stats = stats
        self.selected_target = None
        self._active_target = None
        self._original_forward = layer.forward
        layer._target_path_control = self
        layer.forward = MethodType(_controlled_forward, layer)

    def set_selected_target(self, selected_target):
        """Set the target for the next complete model forward; no RNG is used."""
        self.selected_target = _target_indices(selected_target).clone()
        self._active_target = None

    def remove(self):
        """Restore the original method without changing weights or cached stats."""
        if getattr(self.layer, '_target_path_control', None) is not self:
            raise RuntimeError('the installed target-path control has changed')
        self.layer.forward = self._original_forward
        del self.layer._target_path_control


def _controlled_forward(layer, x, mode):
    control = layer._target_path_control
    if mode == 'norm':
        if x.ndim != 3:
            raise ValueError('CATCH inputs must have shape [batch, time, channel]')
        if control.selected_target is None:
            raise RuntimeError('set_selected_target must precede every target choice')
        index = _target_indices(control.selected_target, x.shape[0], x.shape[-1]).to(x.device)
        rows = torch.arange(x.shape[0], device=x.device)
        # Preserve the native reduction and arithmetic for the visible/own arm.
        layer._get_statistics(x)
        if control.stats == 'fixed':
            layer.mean = layer.mean.clone()
            layer.stdev = layer.stdev.clone()
            layer.mean[rows, 0, index] = 0
            layer.stdev[rows, 0, index] = 1
        normalized = layer._normalize(x)
        if control.content == 'hidden':
            normalized = normalized.clone()
            normalized[rows, :, index] = 0
        control._active_target = index
        return normalized
    if mode in ('denorm', 'transform'):
        if control._active_target is None or len(control._active_target) != x.shape[0]:
            raise RuntimeError('normalization and denormalization must use one target choice')
        # transform is a reference-data transform, not an input masking operation.
        # denorm uses exactly the statistics set in the preceding norm call.
        return control._original_forward(x, mode)
    raise NotImplementedError(mode)


def install_target_paths(model, content='visible', stats='own'):
    """Install once, then call the returned control's set_selected_target method."""
    return TargetPaths(model, content, stats)


def selected_loss(output, target, selected_target):
    """Mean squared error over time and batch for only the selected target."""
    if output.ndim != 3 or output.shape != target.shape:
        raise ValueError('output and target must share [batch, time, channel] shape')
    index = _target_indices(selected_target, output.shape[0], output.shape[-1]).to(output.device)
    rows = torch.arange(output.shape[0], device=output.device)
    return F.mse_loss(output[rows, :, index], target[rows, :, index])


def translation_probe(model, batch, selected_target, delta=3.0):
    """Two eval forwards with paired RNG; report errors, do not choose tolerances.

    Only the selected channel is shifted across its entire window. With other
    inputs unchanged, fixed/hidden predictions must be invariant. In either own
    statistics arm, translation equivariance instead preserves the residual in
    exact arithmetic. Partial-window shifts need not obey the latter identity.
    Floating-point error is reported rather than silently treated as exactness.

    The enclosing Torch RNG states are restored, and requires_grad flags are
    preserved. Callers should check parameter/state hashes as for other probes.
    """
    if model.training:
        raise ValueError('translation_probe requires model.eval()')
    if batch.ndim != 3 or not torch.is_floating_point(batch):
        raise ValueError('batch must be a floating [batch, time, channel] tensor')
    control = getattr(model.revin_layer, '_target_path_control', None)
    if control is None:
        raise ValueError('install_target_paths before the translation probe')
    index = _target_indices(selected_target, batch.shape[0], batch.shape[-1]).to(batch.device)
    rows = torch.arange(batch.shape[0], device=batch.device)
    displacement = torch.as_tensor(delta, device=batch.device, dtype=batch.dtype)
    if displacement.numel() != 1 or not bool(torch.isfinite(displacement)):
        raise ValueError('delta must be a finite scalar')
    changed = batch.clone()
    changed[rows, :, index] = batch[rows, :, index] + displacement
    devices = [batch.device.index if batch.device.index is not None else torch.cuda.current_device()] if batch.is_cuda else []
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(batch.device) if batch.is_cuda else None
        control.set_selected_target(index)
        prediction = model(batch)[0][rows, :, index].clone()
        torch.set_rng_state(cpu_rng)
        if batch.is_cuda:
            torch.cuda.set_rng_state(cuda_rng, batch.device)
        control.set_selected_target(index)
        shifted_prediction = model(changed)[0][rows, :, index].clone()
        actual_shift = (changed[rows, :, index] - batch[rows, :, index]).double()
        prediction_change = shifted_prediction.double() - prediction.double()
        residual_change = actual_shift - prediction_change
        return dict(content=control.content, stats=control.stats, delta=float(displacement),
            prediction_change_max_abs=float(prediction_change.abs().max()),
            prediction_translation_error_max_abs=float((prediction_change-actual_shift).abs().max()),
            residual_change_max_abs=float(residual_change.abs().max()),
            residual_change_minus_shift_max_abs=float((residual_change-actual_shift).abs().max()),
            actual_shift_min=float(actual_shift.min()), actual_shift_max=float(actual_shift.max()))
