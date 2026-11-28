import math

import numpy as np
import pytest
import torch

from wannado.wce.blocks.channel_classic.ppp_cellular_andrews2011 import provision_ppp_stochastic_geo
from wannado.wce.core.geometry import compute_elevation_azimuth, generate_ppp_positions
from wannado.wce.core.units import normalize_channel_power
from wannado.wce.standards.calibration_3gpp import run_3gpp_calibration_suite


def test_power_normalization_projects_out_radial_gradient():
    channel = torch.tensor([1 + 2j, -2 + 1j], dtype=torch.complex128, requires_grad=True)
    normalized = normalize_channel_power(channel, target_power_per_entry=0.5)
    fixed_power = normalized.abs().square().mean()
    torch.testing.assert_close(fixed_power, torch.tensor(0.5, dtype=torch.float64))
    torch.testing.assert_close(torch.autograd.grad(fixed_power, channel)[0], torch.zeros_like(channel))


def test_ppp_respects_annulus_and_zero_count():
    rng = np.random.default_rng(17)
    assert generate_ppp_positions(None, density_per_m2=0.0, rng=rng).shape == (0, 3)
    points = generate_ppp_positions(1024, area_radius_m=100, min_distance_m=99, rng=rng)
    assert np.linalg.norm(points[:, :2], axis=-1).min() >= 99
    result = provision_ppp_stochastic_geo(bs_density_per_km2=0, num_realizations=8, seed=17)
    assert result.metrics["mean_bs_count"] == result.metrics["empirical_coverage_prob"] == 0.0


def test_signed_elevation_and_exact_vertical_distance():
    tx = np.array([0., 0., 10.])
    rx = np.array([[10., 0., 0.], [0., 0., 0.]])
    d2, d3, elevation, _ = compute_elevation_azimuth(tx, rx)
    assert float(d2[-1]) == 0
    assert float(d3[-1]) == 10
    np.testing.assert_allclose(elevation.numpy(), [-math.pi / 4, -math.pi / 2], atol=1e-6)


def test_calibration_rejects_nonfinite_tail_omitted_by_quantiles(monkeypatch):
    from wannado.wce.blocks.channel_3gpp import tr38901_macro_micro as macro
    real = macro.provision_tr38901_uma_umi_rma

    def contaminated(**kwargs):
        result = real(**kwargs)
        result.tensors["pathloss_db"][0] = float("inf")
        return result

    monkeypatch.setattr(macro, "provision_tr38901_uma_umi_rma", contaminated)
    report = run_3gpp_calibration_suite(seed=42, num_links=128)
    assert not report.passed and not report.checks[0].passed


def test_calibration_rejects_empty_population():
    with pytest.raises(ValueError, match="num_links"):
        run_3gpp_calibration_suite(num_links=0)


def test_invalid_physical_inputs_cannot_generate_a_noise_or_geometry_measurement():
    from wannado.wce.core.units import rayleigh_distance_m, thermal_noise_power_watt, wavelength_m

    with pytest.raises(ValueError):
        thermal_noise_power_watt(1., temp_k=-1.)
    with pytest.raises(ValueError):
        wavelength_m(float("nan"))
    with pytest.raises(ValueError):
        rayleigh_distance_m(-1., 3.5e9)
