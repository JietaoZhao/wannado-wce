import hashlib
import json

import numpy as np
import pytest

from wannado.wce.rf.sigmf_compare import compare_sigmf_recordings
from wannado.wce.rf.sigmf_io import read_sigmf_recording, write_sigmf_recording

FS, FC, N = 1.92e6, 3.5e9, 1024


def tones(offset_bins=0, n=N):
    t = np.arange(n)
    return 0.25 * np.exp(2j * np.pi * (128 + offset_bins) * t / n) + 0.125j * np.exp(-2j * np.pi * 64 * t / n)


def write(root, samples=None, **kwargs):
    return write_sigmf_recording(
        tones() if samples is None else samples, root, sample_rate_hz=FS, center_freq_hz=FC, **kwargs
    )


def amend(path, update):
    doc = json.loads(path.read_text())
    update(doc)
    path.write_text(json.dumps(doc))


def test_known_two_tone_gain_offsets_and_byte_digests(tmp_path):
    ref_meta, ref_data = write(tmp_path / "ref", datatype="cf64_le")
    can_meta, can_data = write(tmp_path / "can", tones(-12) * 0.5)
    report = compare_sigmf_recordings(
        ref_data, can_meta, carrier_hz=FC, expected_gain_db=-6.02, max_peak_shift_hz=12 * FS / N
    )
    assert report["passed"], report
    assert report["reference"]["mean_iq_power"] == pytest.approx(0.25**2 + 0.125**2)
    assert report["candidate"]["mean_iq_power"] == pytest.approx((0.25**2 + 0.125**2) / 4)
    assert report["reference"]["peak_offset_hz"] == 128 * FS / N
    assert report["candidate"]["peak_offset_hz"] == 116 * FS / N
    assert report["reference"]["fft_bin_hz"] == FS / N
    assert report["metrics"]["compared_samples"] == N
    assert report["metrics"]["gain_db"] == pytest.approx(20 * np.log10(0.5))
    assert report["metrics"]["peak_shift_hz"] == -12 * FS / N
    for role, meta, data in (("reference", ref_meta, ref_data), ("candidate", can_meta, can_data)):
        assert report[role]["data_sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
        assert report[role]["meta_sha256"] == hashlib.sha256(meta.read_bytes()).hexdigest()
    json.dumps(report, allow_nan=False)
    failed = compare_sigmf_recordings(ref_meta, can_meta, carrier_hz=FC, expected_gain_db=0, max_peak_shift_hz=FS / N)
    assert not failed["passed"] and len(failed["errors"]) == 2
    assert failed["metrics"] == report["metrics"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda d: d["global"].update({"core:sample_rate": 2 * FS}), "Sample rates"),
        (lambda d: d["captures"][0].update({"core:frequency": FC + FS}), "Center frequencies"),
        (lambda d: d["global"].pop("core:sample_rate"), "core:sample_rate"),
        (lambda d: d["captures"][0].pop("core:frequency"), "core:frequency"),
        (lambda d: d["captures"].append({"core:sample_start": 512, "core:frequency": FC + FS}), "fixed-tuning"),
        (lambda d: d["captures"][0].update({"core:sample_start": 128}), "sample zero"),
        (lambda d: d["global"].update({"core:offset": 2}), "starting at zero"),
        (lambda d: d["global"].update({"core:dataset": "other.data"}), "contiguous paired"),
        (lambda d: d["global"].update({"core:sha512": "abcd"}), "SHA-512"),
        (
            lambda d: d["global"].update(
                {"core:extensions": [{"name": "opaque", "version": "1.0.0", "optional": False}]}
            ),
            "required extension",
        ),
    ],
)
def test_incompatible_acquisition_or_integrity_retains_hashes(tmp_path, change, error):
    ref, _ = write(tmp_path / "ref")
    can, _ = write(tmp_path / "can")
    amend(can, change)
    result = compare_sigmf_recordings(ref, can, carrier_hz=FC)
    assert not result["passed"] and not result["metrics"]
    assert error in " ".join(result["errors"])
    assert result["candidate"]["meta_sha256"] == hashlib.sha256(can.read_bytes()).hexdigest()


@pytest.mark.parametrize("amplitude", [0.5, 16])
def test_writer_integer_scale_roundtrip_matches_float_reference(tmp_path, amplitude):
    ref, _ = write(tmp_path / "ref")
    original = amplitude * tones()
    can, _ = write(tmp_path / "can", original, datatype="ci16_le")
    scale = 1 / 32768 if amplitude == 0.5 else max(abs(original.real).max(), abs(original.imag).max()) / 32767
    iq, meta = read_sigmf_recording(can)
    assert meta.extra_global["core:extensions"] == [{"name": "wannado", "version": "1.0.0", "optional": True}]
    assert meta.extra_global["wannado:iq_units_per_count"] == pytest.approx(scale)
    np.testing.assert_allclose(iq.numpy(), original, atol=scale, rtol=0)
    result = compare_sigmf_recordings(
        ref, can, carrier_hz=FC, expected_gain_db=20 * np.log10(amplitude), gain_tolerance_db=0.005
    )
    assert result["passed"], result
    assert result["candidate"]["iq_units_per_count"] == pytest.approx(scale)
    # A third-party ci16 recording without units cannot support quantitative gain.
    amend(can, lambda d: d["global"].pop("wannado:iq_units_per_count"))
    failed = compare_sigmf_recordings(ref, can, carrier_hz=FC)
    assert not failed["passed"] and not failed["metrics"] and "iq_units_per_count" in failed["errors"][0]


def test_writer_preserves_declared_scale_extension_once(tmp_path):
    declared = [
        {"name": "antenna", "version": "1", "optional": True},
        {"name": "wannado", "version": "1.0.0", "optional": False},
    ]
    can, _ = write(tmp_path / "can", datatype="ci16_le", extra_global={"core:extensions": declared})
    assert json.loads(can.read_bytes())["global"]["core:extensions"] == declared
    assert compare_sigmf_recordings(can, can, carrier_hz=FC)["passed"]
    declared[1]["version"] = "2.0.0"
    with pytest.raises(ValueError, match="Conflicting"):
        write(tmp_path / "conflict", datatype="ci16_le", extra_global={"core:extensions": declared})


@pytest.mark.parametrize(
    ("samples", "error"),
    [
        (np.zeros(N), "positive"),
        (tones(n=N // 2), "counts differ"),
        (np.ones(3), "four finite"),
        (np.exp(2j * np.pi * 31 * np.arange(N) / N) + np.exp(2j * np.pi * 64 * np.arange(N) / N), "unique dominant"),
    ],
)
def test_unusable_signal_holds(tmp_path, samples, error):
    ref, _ = write(tmp_path / "ref")
    can, _ = write(tmp_path / "can", samples, datatype="cf64_le")
    result = compare_sigmf_recordings(ref, can, carrier_hz=FC)
    assert not result["passed"] and error in result["errors"][0]
    json.dumps(result, allow_nan=False)


def test_negative_frequency_for_odd_size(tmp_path):
    n = 255
    ref, _ = write(tmp_path / "ref", np.exp(-2j * np.pi * 43 * np.arange(n) / n))
    result = compare_sigmf_recordings(ref, ref, carrier_hz=FC)
    assert result["passed"] and result["reference"]["peak_offset_hz"] == pytest.approx(-43 * FS / n)
    with pytest.raises(ValueError, match="finite"):
        compare_sigmf_recordings(ref, ref, carrier_hz=float("nan"))


@pytest.mark.parametrize(
    ("scope", "field", "value"),
    [
        ("captures", "core:header_bytes", 4),
        ("captures", "core:header_bytes", False),
        ("global", "core:trailing_bytes", 16),
        ("global", "core:trailing_bytes", False),
        ("global", "core:num_channels", 2),
        ("global", "core:num_channels", True),
        ("global", "core:offset", False),
        ("global", "core:extensions", [{"optional": True}]),
        ("global", "core:extensions", [{"name": "wannado", "version": "1.0.0", "optional": "true"}]),
        ("global", "core:extensions", [{"name": "wannado", "version": "2.0.0", "optional": False}]),
        ("global", "core:extensions", [{"name": "env", "version": "1", "optional": True, "extra": 42}]),
    ],
)
def test_invalid_layouts_and_required_extensions_never_produce_gain(tmp_path, scope, field, value):
    ref, _ = write(tmp_path / "ref")
    can, _ = write(tmp_path / "can")

    def change(doc):
        obj = doc["captures"][0] if scope == "captures" else doc["global"]
        obj[field] = value

    amend(can, change)
    result = compare_sigmf_recordings(ref, can, carrier_hz=FC)
    assert not result["passed"] and result["metrics"] == {}
    assert "candidate:" in result["errors"][0]


def test_equivalent_contiguous_segments_and_optional_extensions(tmp_path):
    ref, _ = write(tmp_path / "ref")
    can, _ = write(tmp_path / "can")

    def change(doc):
        doc["captures"].append({"core:frequency": FC, "core:sample_start": N // 2})
        doc["global"]["core:extensions"] = [{"name": "antenna", "version": "27.2", "optional": True}]

    amend(can, change)
    result = compare_sigmf_recordings(ref, can, carrier_hz=FC)
    assert result["passed"] and result["metrics"]["gain_db"] == 0
    amend(can, lambda d: d["captures"][-1].update({"core:global_index": N + 20}))
    assert "discontinuity" in compare_sigmf_recordings(ref, can, carrier_hz=FC)["errors"][0]


def test_unknown_scale_extension_cannot_define_integer_units(tmp_path):
    ref, _ = write(tmp_path / "ref")
    can, _ = write(tmp_path / "can", 16 * tones(), datatype="ci16_le")
    result = compare_sigmf_recordings(ref, can, carrier_hz=FC)
    assert result["passed"]
    amend(can, lambda d: d["global"]["core:extensions"][0].update({"version": "2.0.0", "optional": True}))
    assert "scaling requires" in compare_sigmf_recordings(ref, can, carrier_hz=FC)["errors"][0]
