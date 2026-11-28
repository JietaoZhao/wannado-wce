import json

import numpy as np
import pytest
import torch

from wannado.wce.phy.nr_coding_and_amc import NR_MCS_TABLE_256QAM, QCLDPCCodec
from wannado.wce.rf.sigmf_io import read_sigmf_recording, write_sigmf_recording
from wannado.wce.workspace.link_level_phy import build_qam_constellation


@pytest.mark.parametrize(("name", "zero_axis", "normalizer"), [("QPSK", 1, 2), ("16QAM", 1, 10), ("64QAM", 3, 42), ("256QAM", 5, 170)])
def test_nr_constellation_labels_match_ts38211(name, zero_axis, normalizer):
    symbols, bits = build_qam_constellation(name)
    for axis in (0, 1):
        label = torch.zeros_like(bits[0])
        label[axis] = 1
        actual = symbols[(bits == label).all(dim=1)].item()
        expected = complex(-1 if axis == 0 else 1, -1 if axis == 1 else 1) * zero_axis / np.sqrt(normalizer)
        assert actual == pytest.approx(expected)


def test_nr_mcs_standard_rows_and_rate_matching_lengths():
    rates = {0: 120, 2: 308, 4: 602, 7: 490, 9: 616, 12: 517, 15: 666, 18: 822, 21: 711, 24: 841, 27: 948}
    codec = QCLDPCCodec()
    for row in NR_MCS_TABLE_256QAM:
        rate = rates[row["mcs_index"]] / 1024
        assert row["target_code_rate"] == rate
        assert row["se"] == pytest.approx(rate * row["mod_order"], abs=5e-5)
        for rv in (0, 1, 2, 3):
            pos = codec.select_rate_matched_positions(rate, rv_index=rv)
            assert len(pos) == round(codec.k_info / rate)
            assert np.all((pos >= 0) & (pos < codec.n_mother))


def test_qc_cache_does_not_let_first_caller_choose_graph_seed():
    a = QCLDPCCodec(seed=1)
    b = QCLDPCCodec(seed=2)
    assert not np.array_equal(a._h_full_np, b._h_full_np)
    np.testing.assert_array_equal(a._h_full_np, QCLDPCCodec(seed=1)._h_full_np)


def test_sigmf_cf64_preserves_bits_and_ci16_restores_scale(tmp_path):
    precise = torch.tensor([1.0 + 2**-32 + 1j], dtype=torch.complex128)
    stem = tmp_path / "capture"
    write_sigmf_recording(precise, stem, datatype="cf64_le")
    actual, _ = read_sigmf_recording(stem)
    assert torch.equal(actual, precise)
    source = torch.tensor([1.5 + 0.25j, -2.75 + 0.7j])
    write_sigmf_recording(source, stem, datatype="ci16_le")
    restored, _ = read_sigmf_recording(stem)
    torch.testing.assert_close(restored, source, atol=5e-5, rtol=0)


@pytest.mark.parametrize("issue", ["odd_iq", "missing_datatype", "invalid_rate", "false_count"])
def test_malformed_sigmf_never_invents_samples(tmp_path, issue):
    mp, dp = write_sigmf_recording(np.array([1+1j]), tmp_path / "capture")
    doc = json.loads(mp.read_text())
    if issue == "odd_iq":
        dp.write_bytes(np.array([1., 2., 3.], dtype="<f4").tobytes())
    elif issue == "missing_datatype":
        del doc["global"]["core:datatype"]
    elif issue == "invalid_rate":
        doc["global"]["core:sample_rate"] = -1
    else:
        doc["global"]["core:num_samples"] = 100
    mp.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_sigmf_recording(mp, verify_sha512=False)
