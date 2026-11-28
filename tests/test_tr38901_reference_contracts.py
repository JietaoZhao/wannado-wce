import numpy as np
import pytest

from wannado.wce.blocks.channel_3gpp import tr38901_macro_micro as macro
from wannado.wce.standards.gpp_38901 import (
    CDL_PROFILES,
    TDL_PROFILES,
    compute_los_probability_tr38901,
    compute_pathloss_tr38901_db,
)
from wannado.wce.standards.gpp_38901_3d import CDL_3D_PARAMS


@pytest.mark.parametrize(("profile", "index", "zod", "zoa"), [
    ("CDL-A", 0, 50.2, 125.4),
    ("CDL-B", 10, 100.4, 61.6),
    ("CDL-C", -1, 107.8, 57.0),
    ("CDL-D", 0, 98.5, 81.5),
    ("CDL-E", -1, 104.6, 78.3),
])
def test_38901_release18_cluster_zenith_angles(profile, index, zod, zoa):
    params = CDL_3D_PARAMS[profile]
    assert (params["zod_deg"][index], params["zoa_deg"][index]) == (zod, zoa)


def test_distinct_cdl_and_tdl_e_profiles():
    assert CDL_PROFILES["CDL-E"]["delays_norm"][-1] == 20.6419
    assert TDL_PROFILES["TDL-E"]["delays_norm"][-1] == 20.6519
    assert CDL_PROFILES["CDL-E"]["aod_deg"][-1] == 57.6
    assert CDL_PROFILES["CDL-E"]["aoa_deg"][-1] == -26
    assert CDL_PROFILES["CDL-B"]["aoa_deg"][10] == -83.6
    assert CDL_3D_PARAMS["CDL-D"]["xpr_db"] == 11


@pytest.mark.parametrize(("scenario", "fc"), [("RMa", 31.), ("UMi", 140.), ("UMa", float("nan"))])
def test_pathloss_refuses_out_of_model_band(scenario, fc):
    with pytest.raises(ValueError, match="GHz"):
        compute_pathloss_tr38901_db(scenario, np.array([100.]), fc)


@pytest.mark.parametrize("r,expected", [(0., [1., 1.]), (1., [1., 0.])])
def test_factory_los_clutter_density_limits(r, expected):
    p = compute_los_probability_tr38901("InF-DL", np.array([0., 1.]), clutter_density_r=r)
    np.testing.assert_array_equal(p, expected)


def test_o2i_indoor_distance_uses_minimum_and_extends_basic_path(monkeypatch):
    paths = []
    inside = []
    real = macro.compute_pathloss_tr38901_db
    real_o2i = macro.compute_o2i_penetration_db

    def capture_link(sc, distances, fc, **kw):
        paths.append(distances.copy())
        return real(sc, distances, fc, **kw)

    def capture_o2i(fc, *, d_2d_in_m, **kw):
        inside.append(d_2d_in_m.copy())
        return real_o2i(fc, d_2d_in_m=d_2d_in_m, **kw)

    monkeypatch.setattr(macro, "compute_pathloss_tr38901_db", capture_link)
    monkeypatch.setattr(macro, "compute_o2i_penetration_db", capture_o2i)
    out = macro.provision_tr38901_uma_umi_rma(num_links=2048, num_tx=1, num_rx=1, o2i_fraction=1.0, seed=7)
    assert np.mean(inside[0]) == pytest.approx(25. / 3, abs=0.5)
    np.testing.assert_allclose(paths[0], out.tensors["d_2d_m"].numpy() + inside[0], rtol=1e-6)
