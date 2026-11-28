import math

import pytest
import torch
from scipy.special import j0

from wannado.wce.blocks.channel_classic.rician_los_rice1945 import provision_rician_los
from wannado.wce.core.units import doppler_max_hz


def test_zero_velocity_rician_scatterers_are_static():
    h = provision_rician_los(speed_mps=0, num_steps=5, batch_size=3, device="cpu").tensors["h_nlos"]
    torch.testing.assert_close(h, h[:, :1].expand_as(h), atol=0, rtol=0)


def test_negative_first_lobe_preserved_in_rician_lag_one():
    result = provision_rician_los(speed_mps=50, slot_duration_ms=1, num_steps=2, batch_size=512, device="cpu")
    expected = j0(2 * math.pi * doppler_max_hz(50, 3.5e9) * 0.001)
    assert result.metrics["nlos_temporal_rho"] == pytest.approx(expected, abs=1e-5)
    h = result.tensors["h_nlos"]
    actual = (h[:, 1] * h[:, 0].conj()).mean().real
    assert float(actual) == pytest.approx(expected, abs=0.06)
