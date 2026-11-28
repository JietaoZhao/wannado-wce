import pytest

from wannado.wce.blocks.channel_3gpp.tr38901_cdl_tdl import provision_tr38901_cdl_tdl
from wannado.wce.standards.gpp_38901_3d import generate_tr38901_3d_dualpol_channel


@pytest.mark.parametrize("fc", [0.4999, 100.0001, float("nan")])
@pytest.mark.parametrize("fn", [provision_tr38901_cdl_tdl, generate_tr38901_3d_dualpol_channel])
def test_standard_frequency_range_is_enforced_by_direct_generators(fn, fc):
    with pytest.raises(ValueError, match="GHz"):
        fn(fc_ghz=fc, batch_size=1, num_slots=1, num_subcarriers=1, device="cpu")
