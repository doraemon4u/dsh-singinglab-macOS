"""Apple Silicon MPS spectral transform wrapper.

PyTorch's MPS backend historically lacks complete or stable support for STFT
and complex-valued spectral operations used by RMVPE / FCPE mel frontends.
Keeping the lightweight mel spectrogram on CPU while running the neural network
on MPS matches upstream Applio's device strategy.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _move_output(value, device: torch.device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_output(v, device) for v in value)
    if isinstance(value, list):
        return [_move_output(v, device) for v in value]
    return value


class CPUSpectralTransform(nn.Module):
    """Run a spectral frontend on CPU and return tensors on the input device."""

    def __init__(self, transform: nn.Module):
        super().__init__()
        self.transform = transform.to("cpu")

    def _apply(self, fn, recurse: bool = True):
        # Keep wrapped spectral buffers/parameters pinned on CPU even when a
        # parent module calls .to("mps").
        return self

    def forward(self, audio: torch.Tensor, *args, **kwargs):
        target_device = audio.device
        out = self.transform(audio.to("cpu"), *args, **kwargs)
        return _move_output(out, target_device)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.transform, name)
