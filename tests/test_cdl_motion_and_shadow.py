import numpy as np
import pytest
import torch

from wannado.wce.standards.gpp_38901_3d import (
    CDL_3D_PARAMS,
    CDL_PROFILES,
    SpatialConsistencyField,
    generate_tr38901_3d_dualpol_channel,
)


def two_taps(monkeypatch, zenith):
    """Synthetic equal-power taps isolate the specular and diffuse coefficients."""
    prof = dict(CDL_PROFILES["CDL-D"])
    prof.update(
        delays_norm=np.array([0, 1]),
        powers_db=np.array([0, 0]),
        aoa_deg=np.zeros(2),
        aod_deg=np.zeros(2),
    )
    monkeypatch.setitem(CDL_PROFILES, "CDL-D", prof)
    params = dict(CDL_3D_PARAMS["CDL-D"])
    params.update(zod_deg=np.full(2, zenith), zoa_deg=np.full(2, zenith))
    for key in ("c_asd_deg", "c_asa_deg", "c_zsd_deg", "c_zsa_deg"):
        params[key] = 0
    monkeypatch.setitem(CDL_3D_PARAMS, "CDL-D", params)


def siso(**kwargs):
    return generate_tr38901_3d_dualpol_channel(
        "CDL-D", tx_panel=(1, 1), rx_panel=(1, 1), dual_pol=False,
        num_subcarriers=2, numerology_mu=0, device="cpu", **kwargs
    )["h_freq"][:, 0, 0]


def test_horizontal_motion_vertical_arrival_has_zero_doppler(monkeypatch):
    two_taps(monkeypatch, 0)
    h = siso(batch_size=8, num_slots=4, speed_mps=20)
    torch.testing.assert_close(h[..., 1:], h[..., :1].expand_as(h[..., 1:]))


def test_equal_tabulated_specular_and_diffuse_power(monkeypatch):
    two_taps(monkeypatch, 90)
    # For delay 1/(2*SCS), the two frequency samples are a-b and a+b.
    h = siso(batch_size=1024, num_slots=1, speed_mps=0, delay_spread_ns=1e9 / 30000)
    spec_power = (h[:, 1] + h[:, 0]).abs().square().mean()
    diffuse_power = (h[:, 1] - h[:, 0]).abs().square().mean()
    assert float(spec_power / diffuse_power) == pytest.approx(1, abs=0.12)


def test_shadow_field_at_coincident_and_reordered_positions():
    field = SpatialConsistencyField(seed=5, decorr_distance_m=2)
    pts = np.array([[0, 3], [2, 4], [2, 4]], dtype=float)
    start = field.step_positions(pts)
    assert start[1] == start[2]
    np.testing.assert_array_equal(field.step_positions(pts[[2, 1, 0]]), start[[2, 1, 0]])
    move = field.step_positions(np.array([[4, 5], [4, 5], [0, 3]]))
    assert move[0] == move[1]
    assert move[2] == start[0]
