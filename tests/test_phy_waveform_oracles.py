import math

import pytest
import torch

from wannado.wce.phy.differentiable_phy import DifferentiableWirelessLink
from wannado.wce.rf.impairments import apply_phase_noise, apply_rapp_pa
from wannado.wce.workspace.link_level_phy import evaluate_link_level_phy


def test_null_stream_has_zero_information_and_finite_gradient():
    bits = torch.zeros(1, 3, 2, 4, dtype=torch.int64)
    h = torch.diag(torch.tensor([1., 0.], dtype=torch.complex64))[None].requires_grad_()
    out = DifferentiableWirelessLink()(bits, h_mimo=h)
    torch.testing.assert_close(out["llrs"][:, :, 1], torch.zeros_like(out["llrs"][:, :, 1]))
    out["bce_loss"].backward()
    assert torch.isfinite(h.grad).all() and h.grad.abs().max() > 0


@pytest.mark.parametrize("eq", ["mmse", "zf"])
def test_rank_deficient_high_snr_retains_finite_outputs(eq):
    h = torch.ones(1, 2, 2, dtype=torch.complex64)
    bits = torch.zeros(1, 4, 2, 4, dtype=torch.int64)
    out = DifferentiableWirelessLink(equalizer=eq)(bits, h_mimo=h, snr_db=120)
    assert torch.isfinite(out["llrs"]).all()
    assert torch.allclose(out["x_hat"][..., 0], out["x_hat"][..., 1], atol=0.01)


def test_single_stream_implicit_axis_preserves_bit_shape():
    bits = torch.zeros(1, 3, 4)
    out = DifferentiableWirelessLink()(bits, h_mimo=torch.ones(1, 1, 1))
    assert out["llrs"].shape == bits.shape


def test_long_channel_tap_exceeding_short_prefix_creates_isi():
    taps = torch.zeros(16, dtype=torch.complex64)
    taps[12] = 1.
    h = torch.fft.fftshift(torch.fft.fft(taps)).reshape(1, 1, 1, 16)
    kw = {"estimator": "genie", "coded": False, "equalizer": "mrc", "snr_db": 80., "num_blocks": 8, "num_subcarriers": 16, "seed": 66}
    short = evaluate_link_level_phy(h, cp_length=8, **kw)
    long = evaluate_link_level_phy(h, cp_length=12, **kw)
    assert short.evm_pct > 10 and long.evm_pct < 0.1


def test_wiener_phase_increment_variance_matches_linewidth():
    x = torch.ones(64, 256, dtype=torch.complex64)
    fs, offset, level = 1e6, 1e4, -95.
    y = apply_phase_noise(x, sample_rate_hz=fs, freq_offset_hz=offset, phase_noise_dbc_hz=level, seed=32)
    var = torch.angle(y[:, 1:] * y[:, :-1].conj()).var().item()
    assert var == pytest.approx((2 * math.pi * offset) ** 2 * 10 ** (level / 10) / fs, rel=.04)


def test_rapp_ibo_is_scale_invariant_down_to_weak_received_signals():
    x = torch.tensor([0, 1+2j, 4-3j], dtype=torch.complex64)
    y = apply_rapp_pa(x, ibo_db=0)
    small = (x * 1e-10).requires_grad_()
    torch.testing.assert_close(apply_rapp_pa(small, ibo_db=0) / 1e-10, y)
    apply_rapp_pa(small, ibo_db=0).real.sum().backward()
    assert torch.isfinite(small.grad).all()
