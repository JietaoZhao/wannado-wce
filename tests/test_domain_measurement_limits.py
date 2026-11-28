"""Measurement contracts at zero observation power and finite sample count."""

import numpy as np
import pytest
import torch

from wannado.wce import (
    ComposedWirelessEnv,
    compose_wce_spec,
    provision_isac_jsac_channel,
    provision_ntn_leo_satellite,
    provision_pls_covert_antijamming,
    provision_wifi_sensing_80211bf,
)


def test_communication_only_omits_unobservable_range_bound():
    result = provision_isac_jsac_channel(comm_power_split=1., batch_size=3, device="cpu")
    assert result.metrics["comm_spectral_efficiency_bps_hz"] > 0
    assert not result.diagnostics["sensing_observable"]
    assert "range_rmse_crb_m" not in result.metrics and result.tensors["range_crb_m"].numel() == 0
    spec, _ = compose_wce_spec("UMa ISAC")
    env = ComposedWirelessEnv(spec, batch_size=2, seed=1)
    assert env.step(power_scale=0.).sensing_crb_range_m is None


def test_isac_allocations_must_be_physical():
    with pytest.raises(ValueError, match="comm_power_split"):
        provision_isac_jsac_channel(comm_power_split=1.5, batch_size=3, device="cpu")


def test_ntn_zenith_and_out_of_domain_geometry():
    result = provision_ntn_leo_satellite(orbit_altitude_km=600., elevation_deg=90., num_samples=4)
    assert result.metrics["slant_range_km"] == pytest.approx(600.)
    assert result.metrics["one_way_delay_ms"] == pytest.approx(6e8 / 299792458.)
    assert abs(result.metrics["orbital_doppler_hz"]) < 1e-8
    with pytest.raises(ValueError, match="elevation_deg"):
        provision_ntn_leo_satellite(elevation_deg=100., num_samples=4)


def test_single_packet_csi_window_has_zero_observed_variance():
    result = provision_wifi_sensing_80211bf(num_packets=1, batch_size=2, device="cpu")
    assert result.metrics["csi_temporal_variance"] == 0.


def test_secrecy_rate_preserves_weak_signal_and_positive_part():
    from wannado.wce.core.utils import complex_normal, set_global_seed

    count = 64
    set_global_seed(72)
    b = complex_normal((count,), variance=1.).abs().double().square() * 1e-8
    e = complex_normal((count,), variance=1.).abs().double().square() * 1e-8
    expected = ((torch.log1p(b) - torch.log1p(e)) / np.log(2.)).clamp_min(0.)
    result = provision_pls_covert_antijamming(bob_snr_db=-80., eve_snr_db=-80., batch_size=count,
                                              blocklength_n=2, device="cpu", seed=72)
    assert (expected == 0.).any() and (expected > 0.).any()
    torch.testing.assert_close(result.tensors["secrecy_rate"].double(), expected, atol=1e-14, rtol=1e-5)
