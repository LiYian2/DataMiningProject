"""Target-excluding CATCH with independently gated identity and visible state.

Every arm has a shared mask token. ID adds a zero-initialized target residual;
state adds each other original channel's mean and log(1 + standard deviation).
These offsets enter both the raw mask generator and transformer input, once.
"""
import torch
from torch import nn
from torch.nn import functional as F


class StateIdentity(nn.Module):
    def __init__(self, control, dimension, identity, state):
        super().__init__()
        # control is a plain object, not a registered copy of the parent model.
        self.control = control
        self.identity = bool(identity)
        self.state = bool(state)
        self.mask_token = nn.Parameter(torch.empty(dimension))
        nn.init.normal_(self.mask_token, std=0.02)
        self.target_residual = nn.Embedding(15, dimension)
        nn.init.zeros_(self.target_residual.weight)
        self.state_projection = nn.Linear(2, dimension, bias=False)
        self.last_features = None

    def forward(self, tokens):
        layer = self.control.layer
        selected = self.control._active_target
        if selected is None:
            raise RuntimeError('set_selected_target and RevIN norm must run first')
        batch, channels = len(selected), tokens.shape[1]
        if tokens.shape[0] % batch:
            raise ValueError('patches must be contiguous within each input window')
        indicator = F.one_hot(selected, num_classes=channels).to(tokens.dtype)
        visible = (torch.arange(channels, device=tokens.device) < 29)[None, :]
        visible = visible & ~indicator.bool()
        features = torch.stack((layer.mean[:, 0], torch.log1p(layer.stdev[:, 0])), -1)
        features = features * visible[:, :, None]
        self.last_features = features.detach()
        target_token = self.mask_token + float(self.identity) * self.target_residual(selected)
        offset = (float(self.state) * self.state_projection(features)
                  + indicator[:, :, None] * target_token[:, None, :])
        offset = offset.repeat_interleave(tokens.shape[0] // batch, dim=0)
        return tokens + offset  # out of place: the two consumers share raw tokens


def install_conditioning(model, identity, state):
    control = model.revin_layer._target_path_control
    adapter = StateIdentity(control, 2 * model.patch_size, identity, state)
    model.state_identity = adapter

    def condition(_module, args):
        return (adapter(args[0]), *args[1:])

    return [model.mask_generator.register_forward_pre_hook(condition),
            model.frequency_transformer.register_forward_pre_hook(condition)]
