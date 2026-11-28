import math

import numpy as np
import torch

from wannado.wce.blocks.channel_3gpp.tr38901_cdl_tdl import provision_tr38901_cdl_tdl
from wannado.wce.standards.gpp_38901 import CDL_PROFILES, TDL_PROFILES


def series(profile):
    r = provision_tr38901_cdl_tdl(
        profile=profile,
        device="cpu",
        num_slots=4,
        num_subcarriers=1,
        batch_size=1024,
        num_rx=1,
        num_tx=1,
        speed_mps=30,
        numerology_mu=0,
        seed=29,
    )
    return r.tensors["h_freq"].reshape(1024, 4), r.metrics["max_doppler_hz"]


def test_single_diffuse_tdl_tap_has_jakes_envelope_covariance(monkeypatch):
    monkeypatch.setitem(TDL_PROFILES, "TDL-A", {"delays_norm": [0], "powers_db": [0]})
    h, fd = series("TDL-A")
    # Proper complex Gaussian fading gives corr(|h0|², |h1|²) = J0(2π fd Δt)².
    samples = h[:, :2].abs().square().T
    actual = torch.corrcoef(samples)[0, 1]
    j0 = torch.special.bessel_j0(torch.tensor(2 * math.pi * fd * 0.001))
    torch.testing.assert_close(actual, j0.square(), atol=0.10, rtol=0)


def test_single_specular_tdl_frequency_is_point_seven_fd(monkeypatch):
    monkeypatch.setitem(TDL_PROFILES, "TDL-D", {"delays_norm": [0], "powers_db": [0], "k_db": 13.3})
    h, fd = series("TDL-D")
    phase = 2 * math.pi * 0.7 * fd * 0.001
    torch.testing.assert_close(h[:, 1], h[:, 0] * np.exp(1j * phase))


def test_single_specular_cdl_side_arrival_has_no_horizontal_doppler(monkeypatch):
    monkeypatch.setitem(
        CDL_PROFILES,
        "CDL-D",
        {
            "delays_norm": [0],
            "powers_db": [0],
            "k_db": 13.3,
            "aod_deg": [0],
            "aoa_deg": [90],
        },
    )
    h, _ = series("CDL-D")
    torch.testing.assert_close(h[:, 1:], h[:, :1].expand_as(h[:, 1:]))
