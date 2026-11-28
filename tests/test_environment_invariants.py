"""Analytic regressions for causal composition, stream independence and telemetry budgets."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from wannado.wce import ComposedWirelessEnv, ORANKPMTelemetryAdapter, compose_wce_spec


def _env(**updates):
    spec, _ = compose_wce_spec("3.5 GHz UMa MIMO scheduling")
    return ComposedWirelessEnv(replace(spec, **updates), batch_size=4, seed=12)


def test_zero_doppler_has_no_fading_innovation():
    env = _env(max_speed_mps=0.)
    initial = env.reset(seed=8)
    following = env.step()
    torch.testing.assert_close(following.h_small, initial.h_small, atol=0, rtol=0)


def test_stateless_training_sampler_does_not_change_rollout():
    env = _env(max_speed_mps=12.)
    env.reset(seed=9)
    expected = env.step()
    env.reset(seed=9)
    imp = env.sample_channel_tensor(7)
    actual = env.step()
    torch.testing.assert_close(actual.h_small, expected.h_small, atol=0, rtol=0)
    env.reset(seed=9)
    torch.testing.assert_close(env.sample_channel_tensor(7), imp, atol=0, rtol=0)


def test_genie_channel_stays_in_offline_baseline():
    env = _env(csi_assumption="ideal_genie_baseline")
    assert torch.isfinite(env.step().h_csi_estimated).all()
    with pytest.raises(ValueError, match="ideal_genie_baseline"):
        env.as_gym_env(multi_user=True)


def test_prb_indications_conserve_integer_resource_grid():
    kpm = ORANKPMTelemetryAdapter(_env(), total_prbs=2)
    report = kpm.reset(seed=3)
    used = [r["RRU.PrbUsedDl"] for r in report.ue_measurements]
    assert sum(used) == report.cell_metrics["RRU.PrbUsedDl"] == 2
    assert all(row["DRB.UEThpDl"] == 0 for row in report.ue_measurements if row["RRU.PrbUsedDl"] == 0)


@pytest.mark.parametrize("allocation", [[-1, 1, 2, 3], [1, 2], [np.nan, 1, 2, 3]])
def test_malformed_resource_allocation_rejected_before_slot(allocation):
    kpm = ORANKPMTelemetryAdapter(_env(), total_prbs=5)
    kpm.reset(seed=1)
    slot = kpm.env._slot_idx
    with pytest.raises(ValueError, match="prb_allocation"):
        kpm.step_indication(rc_control={"prb_allocation": allocation})
    assert kpm.env._slot_idx == slot


def test_slot_kpm_reports_units_and_scheduled_queue_service(monkeypatch):
    kpm = ORANKPMTelemetryAdapter(_env(), total_prbs=12)
    monkeypatch.setattr(kpm.env, "_draw_slot_arrivals_bits", lambda: np.zeros(4))
    empty = kpm.reset(seed=3)
    assert all(row["DRB.UEThpDl"] == 0 for row in empty.ue_measurements)
    kpm.env._queue_bits.fill(1e9)
    before = kpm.env._queue_bits.copy()
    out = kpm.step_indication(rc_control={"prb_allocation": [1, 0, 0, 0]})
    served = before - kpm.env._queue_bits
    assert served[0] > 0
    np.testing.assert_equal(0, served[1:])
    for bits, row in zip(served, out.ue_measurements, strict=True):
        assert row["DRB.UEThpDl"] == pytest.approx(bits / kpm.env.slot_sec / 1e3, abs=.0001)
    assert out.cell_metrics["DRB.CellThpDl_Mbps"] == pytest.approx(served.sum()/kpm.env.slot_sec/1e6, abs=.0001)


def test_external_adapter_preserves_per_batch_channels_and_validates_real_inputs():
    from wannado.wce import ChannelModuleAdapter, verify_external_channel_adapter

    x = torch.ones((2, 2), dtype=torch.complex64, requires_grad=True)
    h = torch.tensor([1j, 2j])
    link = ChannelModuleAdapter(lambda _: h, add_noise=False)
    y = link(x)
    torch.testing.assert_close(y, torch.tensor([[1j, 1j], [2j, 2j]]))
    assert not verify_external_channel_adapter(torch.ones(3, 1, 1))["ok"]
    assert not verify_external_channel_adapter(torch.ones(0, 1, 1, dtype=torch.complex64),
                                               expect_normalized=False)["ok"]


def test_rank_deficient_high_snr_rzf_stays_finite():
    env = _env(num_tx=8, num_rx=1, csi_assumption="ideal_genie_baseline", tx_power_dbm=160.)
    env.enable_mu_mimo_interference = True
    env._h_state.fill(1.)
    env._large_scale_gain.fill(1.)
    out = env.step(packet_bits=0.)
    assert np.isfinite(out.mean_snr_db)
    assert out.achievable_rate_bps_hz == pytest.approx(np.log2(1+1/3), rel=1e-6)


def test_composed_farfield_uses_actual_vertical_upa_geometry():
    env = _env(num_tx=4, num_rx=1)
    distances = np.full(4, 1e5)
    h = env._build_spatial_manifold_los(4, distances, np.random.default_rng(13))
    # All sampled rays lie in the horizontal plane: z-separated elements share phase.
    np.testing.assert_allclose(h[:, :, 0], h[:, :, 1], atol=2e-5)
    mixed = distances.copy()
    mixed[0] = env.rayleigh_zr * .25
    hm = env._build_spatial_manifold_los(4, mixed, np.random.default_rng(13))
    np.testing.assert_allclose(hm[1:], h[1:], atol=2e-5)


def test_ntn_explicit_slant_is_individual_and_persists():
    env = _env(blocks_selected=["ntn_leo_satellite"])
    env._is_los[:] = True
    env._shadow_db.fill(0.)
    d = np.array([5e5, 1e6, 5e5, 1e6])
    env.step(distances_m=d)
    np.testing.assert_allclose(env._large_scale_gain[::2]/env._large_scale_gain[1::2], 4., rtol=1e-6)
    gain = env._large_scale_gain.copy()
    env.step(rain_rate_mm_hr=0.)
    np.testing.assert_equal(env._large_scale_gain, gain)
    env.step(rx_pos_3d=np.column_stack((np.zeros(4), np.zeros(4), d)))
    np.testing.assert_allclose(env._large_scale_gain, gain, rtol=1e-6)


def test_singular_covariance_lmmse_projector():
    from wannado.wce.blocks.baselines.ls_lmmse_csi import provision_ls_lmmse_csi

    result = provision_ls_lmmse_csi(corr_rho=1., dim=4, pilot_snr_db=100., batch_size=8, device="cpu")
    h = result.tensors["h_true"]
    torch.testing.assert_close(h, h[:, :1].expand_as(h), atol=3e-6, rtol=1e-6)
    assert result.metrics["lmmse_nmse_linear"] <= 2e-9


def test_explicit_zero_power_mutes_user():
    env = _env()
    env.enable_mu_mimo_interference = True
    env.step(per_user_power_weights=[0, 1, 2, 3])
    assert env._last_se[0] == 0
    assert np.all(env._last_se[1:] > 0)


@pytest.mark.parametrize("overrides", [{"packet_bits": np.nan}, {"per_user_power_weights": [1., -1., 1., 1.]},
                                       {"distances_m": [3., 2., np.inf, 1.]}, {"power_scale": np.nan}])
def test_invalid_slot_controls_rejected_without_state_changes(overrides):
    env = _env()
    expected = env.reset(seed=2)
    with pytest.raises(ValueError):
        env.step(**overrides)
    assert env._slot_idx == 1
    assert torch.equal(expected.h_small, env._history[-1].h_small)


@pytest.mark.parametrize("time_varying", [False, True])
def test_mimo_waveform_matches_symbolwise_complex_channel_and_adjoint(time_varying):
    from wannado.wce import ChannelModuleAdapter

    h = torch.tensor([[[1+1j, 2], [3j, 4-1j]]], dtype=torch.complex64)
    x = torch.tensor([[[1j, 1], [2, 1j]]], dtype=torch.complex64, requires_grad=True)
    coefficients = torch.stack((h, -1j*h), dim=-1) if time_varying else h
    expected = torch.stack([(coefficients[..., t] if time_varying else h) @ x[..., t:t+1]
                            for t in range(2)], dim=-1).squeeze(-2)
    actual = ChannelModuleAdapter(lambda _: coefficients, add_noise=False)(x)
    torch.testing.assert_close(actual, expected)
    reference_grad, = torch.autograd.grad(expected.abs().square().sum(), x)
    actual_grad, = torch.autograd.grad(actual.abs().square().sum(), x)
    torch.testing.assert_close(actual_grad, reference_grad)


def test_weak_external_links_preserve_unit_power_and_reconstruction():
    from wannado.wce import adapt_external_channel_tensor, verify_external_channel_adapter

    raw = torch.tensor([1e-14j, 1+0j], dtype=torch.complex64).reshape(2, 1, 1)
    small, gain = adapt_external_channel_tensor(raw)
    torch.testing.assert_close(small.abs().square().flatten(), torch.ones(2), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(small * gain[:, None, None].sqrt(), raw, atol=0, rtol=1e-6)
    assert verify_external_channel_adapter(small)["ok"]
    masked = torch.tensor([.25, 1.75]).sqrt().to(torch.complex64).reshape(2, 1, 1)
    assert not verify_external_channel_adapter(masked)["ok"]
    with pytest.raises(ValueError, match="zero"):
        adapt_external_channel_tensor(torch.tensor([0+0j, 1+0j]))


def test_external_verification_keeps_parameters_and_gradients_intact():
    from wannado.wce import adapt_external_channel_tensor, verify_external_channel_adapter

    raw = torch.ones(2, 1, 2, dtype=torch.complex64, requires_grad=True)
    small, gain = adapt_external_channel_tensor(raw)
    assert verify_external_channel_adapter(small)["autograd_ok"]
    assert raw.grad is None
    gradient, = torch.autograd.grad((small * gain[:, None, None].sqrt()).real.sum(), raw)
    torch.testing.assert_close(gradient, torch.ones_like(raw))
