import json
import math

import numpy as np
import pytest
import torch

from wannado.wce.phy.nr_coding_and_amc import QCLDPCCodec, evaluate_harq_amc_link
from wannado.wce.rf.impairments import RFImpairmentChain, apply_adc_quantization, apply_cfo
from wannado.wce.rf.sigmf_io import read_sigmf_recording, write_sigmf_recording
from wannado.wce.workspace.link_level_phy import evaluate_link_level_phy


def test_punctured_qc_codeword_satisfies_all_check_rows():
    c = QCLDPCCodec(z_lift=8)
    u = torch.randint(0, 2, (1, c.k_info), generator=torch.Generator().manual_seed(18))
    llr = (1 - 2 * c.encode(u).float()) * 15
    llr[:, c.k_info + 2:] = 0
    word, info = c.decode_min_sum(llr)
    torch.testing.assert_close(info.long(), u)
    assert torch.equal(word, c.encode(info))


def test_harq_measures_comb_pilot_overhead_and_rounded_rate():
    opts = {"num_blocks": 2, "num_subcarriers": 8, "num_symbols": 4, "estimator": "genie", "mcs_index": 4,
            "dmrs_symbol_indices": (1, 1), "pilot_spacing": 4, "snr_db": 40., "device": "cpu"}
    run = evaluate_harq_amc_link(torch.ones(1, 1, 1, 8, 4), **opts)
    assert run.residual_bler == 0
    data_uses = math.ceil(round(64 / (602 / 1024)) / 2)
    assert run.effective_throughput_bps_hz == pytest.approx(64 / data_uses * (1 - 2/32))


def test_single_stream_explicit_channel_gain_affects_evidence():
    ch = torch.ones(1, 1, 1, 8, dtype=torch.complex64)
    options = {"num_blocks": 2, "num_subcarriers": 8, "estimator": "genie", "coded": False,
               "snr_db": 0., "equalizer": "mrc", "device": "cpu"}
    normal = evaluate_link_level_phy(ch, **options)
    attenuated = evaluate_link_level_phy(ch * .1, **options)
    assert normal.mean_post_sinr_db - attenuated.mean_post_sinr_db == pytest.approx(20)
    high = evaluate_harq_amc_link(ch[..., None], num_blocks=1, num_subcarriers=8, snr_db=20., max_harq_tx=1)
    low = evaluate_harq_amc_link(ch[..., None] * .01, num_blocks=1, num_subcarriers=8, snr_db=20., max_harq_tx=1)
    assert low.mcs_index < high.mcs_index


def test_rf_aligned_evm_is_dimensionless_across_output_gains():
    x = torch.tensor([[1, 1j, -1, -1j]])
    y = x + .1 * x.conj()
    chain = RFImpairmentChain()
    assert chain.measure_distortion(x, y)["evm_pct"] == pytest.approx(10., abs=1e-4)
    assert chain.measure_distortion(x, .25 * y)["evm_pct"] == pytest.approx(10., abs=1e-4)


@pytest.mark.parametrize("f,kwargs", [(apply_adc_quantization, {"clip_sigma": 0}), (apply_cfo, {"sample_rate_hz": 0,"cfo_hz": 1})])
def test_invalid_rf_sampling_parameters_raise(f, kwargs):
    with pytest.raises(ValueError):
        f(torch.ones(1,4), **kwargs)


@pytest.mark.parametrize("issue", ["wrong_version_type", "channels", "header", "nonfinite_frequency"])
def test_unsupported_or_invalid_sigmf_layouts_fail_before_decoding(tmp_path, issue):
    mp, _ = write_sigmf_recording(np.ones(4), tmp_path/"rec")
    doc = json.loads(mp.read_text())
    if issue == "wrong_version_type":
        doc["global"]["core:version"] = None
    elif issue == "channels":
        doc["global"]["core:num_channels"] = 2
    elif issue == "header":
        doc["captures"][0]["core:header_bytes"] = 8
    else:
        doc["captures"][0]["core:frequency"] = float("nan")
    mp.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        read_sigmf_recording(mp)


def test_harq_first_symbol_precoder_ignores_future_csi():
    from wannado.wce.phy.nr_coding_and_amc import _transmit_qam_2d_slot

    h = torch.zeros(1, 1, 2, 8, 4, dtype=torch.complex64)
    h[:, :, 0] = 1
    future = h.clone()
    future[:, :, 0, :, 1:] = 0
    future[:, :, 1, :, 1:] = 10
    kw = {"modulation": "QPSK", "snr_db": 30., "equalizer": "mrc", "estimator": "genie",
          "dmrs_symbol_indices": (1, 3), "pilot_spacing": 4}
    bits = np.zeros((1, 2), dtype=np.uint8)  # First data RE, symbol zero.
    torch.manual_seed(45)
    original = _transmit_qam_2d_slot(bits, h, **kw)[0]
    torch.manual_seed(45)
    changed = _transmit_qam_2d_slot(bits, future, **kw)[0]
    torch.testing.assert_close(original, changed)


@pytest.mark.parametrize("field,val", [("num_blocks", 0), ("harq_mode", "typo"), ("target_bler", 0), ("dmrs_symbol_indices", ())])
def test_invalid_harq_experiment_cannot_produce_evidence(field, val):
    options = {"mcs_index": 4, "num_subcarriers": 8, "num_blocks": 1}
    options[field] = val
    with pytest.raises(ValueError):
        evaluate_harq_amc_link(torch.ones(1, 1, 1, 8, 4), **options)
