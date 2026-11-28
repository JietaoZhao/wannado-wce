"""Editable synthetic narrowband MIMO fixture with diffuse and coherent paths."""

import math

import torch
from torch import nn

from wannado.wce.intake.spec import WCESpec


class TwoPathChannel(nn.Module):
    channel: torch.Tensor

    def __init__(self, spec: WCESpec, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        diffuse = torch.randn(spec.num_rx, spec.num_tx, generator=generator, dtype=torch.complex64)
        phase = 0.37 * torch.arange(spec.num_tx) + 0.23 * torch.arange(spec.num_rx)[:, None]
        h = (diffuse + 1.5 * torch.exp(1j * phase)) / math.sqrt(3.25 * spec.num_tx)
        self.register_buffer("channel", h)
        self.rx_phase = nn.Parameter(torch.zeros(spec.num_rx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.channel.T) * torch.exp(1j * self.rx_phase)


def build_channel(spec: WCESpec, seed: int) -> nn.Module:
    return TwoPathChannel(spec, seed)
