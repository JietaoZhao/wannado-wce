"""Compare recorded complex IQ under an explicitly shared amplitude and frequency convention."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from wannado.wce.rf.sigmf_io import _decode_sigmf_recording, _resolve_sigmf_paths


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be an explicit finite number.")
    return float(value)


def _index(obj: dict[str, Any], name: str, default: int) -> int:
    value = obj.get(name, default)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{name} must be a nonnegative 63-bit integer.")
    return value


def _extension_versions(glob: dict[str, Any]) -> dict[str, str]:
    extensions = glob.get("core:extensions", [])
    if not isinstance(extensions, list):
        raise TypeError("Expected an array of SigMF extension declarations.")
    versions: dict[str, str] = {}
    for ext in extensions:
        if not isinstance(ext, dict) or set(ext) != {"name", "version", "optional"}:
            raise ValueError("Extension declarations require exactly name, version and optional.")
        name, version, optional = ext["name"], ext["version"], ext["optional"]
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(version, str)
            or not version
            or type(optional) is not bool
        ):
            raise ValueError("Invalid extension declaration type or empty name/version.")
        if name in versions:
            raise ValueError("Duplicate extension declaration.")
        if not optional and (name, version) != ("wannado", "1.0.0"):
            raise ValueError("Recording declares an unsupported required extension.")
        versions[name] = version
    return versions


def _fixed_center(captures: list[dict[str, Any]], count: int) -> float:
    if not captures or captures[0].get("core:sample_start") != 0:
        raise ValueError("Capture must start at sample zero.")
    last = -1
    center = _number(captures[0].get("core:frequency"), "core:frequency")
    if abs(center) > 1e12:
        raise ValueError("core:frequency is outside the SigMF range.")
    first_index = _index(captures[0], "core:global_index", 0)
    for segment in captures:
        start = _index(segment, "core:sample_start", -1)
        if start <= last:
            raise ValueError("Capture starts must increase strictly.")
        last = start
        if start >= count:
            continue
        if _index(segment, "core:global_index", start) != first_index + start:
            raise ValueError("The captured sample stream contains a discontinuity.")
        if _number(segment.get("core:frequency"), "core:frequency") != center:
            raise ValueError("Comparison needs fixed-tuning captures without retuning.")
    return center


def _measure(path: str | Path, record: dict[str, Any]) -> None:
    meta_path, data_path = _resolve_sigmf_paths(path)
    meta_bytes = meta_path.read_bytes()
    record.update(meta_filename=meta_path.name, meta_sha256=hashlib.sha256(meta_bytes).hexdigest())
    data = data_path.read_bytes()
    record.update(data_filename=data_path.name, data_sha256=hashlib.sha256(data).hexdigest())
    doc = json.loads(meta_bytes)
    if not isinstance(doc, dict) or not isinstance(doc.get("global"), dict):
        raise TypeError("Expected SigMF global metadata.")
    glob, captures = doc["global"], doc.get("captures")
    if glob.get("core:metadata_only", False) is not False or "core:dataset" in glob or _index(glob, "core:offset", 0):
        raise ValueError("Comparison needs a contiguous paired dataset starting at zero.")
    if _index(glob, "core:num_channels", 1) != 1 or _index(glob, "core:trailing_bytes", 0):
        raise ValueError("Comparison needs one channel without trailing bytes.")
    if not isinstance(captures, list) or not captures or not all(isinstance(s, dict) for s in captures):
        raise ValueError("Expected fixed-tuning capture metadata.")
    if any(_index(s, "core:header_bytes", 0) for s in captures):
        raise ValueError("Comparison cannot decode capture header bytes.")
    rate = _number(glob.get("core:sample_rate"), "core:sample_rate")
    if not 0 < rate <= 1e12:
        raise ValueError("core:sample_rate is outside the SigMF range.")
    dtype = glob.get("core:datatype")
    versions = _extension_versions(glob)
    scale = glob.get("wannado:iq_units_per_count")
    if dtype == "ci16_le":
        if _number(scale, "ci16 wannado:iq_units_per_count") <= 0:
            raise ValueError("The ci16 quantization scale must be positive.")
        if versions.get("wannado") != "1.0.0":
            raise ValueError("IQ count scaling requires a declared wannado extension version 1.0.0.")
    elif "wannado:iq_units_per_count" in glob:
        raise ValueError("The per-count quantization scale applies only to integer recordings.")
    tensor, meta = _decode_sigmf_recording(doc, data, data_path)
    iq = tensor.numpy().astype(np.complex128, copy=False)
    n = meta.num_samples
    center = _fixed_center(captures, n)
    record.update(
        datatype=dtype, sample_count=n, sample_rate_hz=rate, center_frequency_hz=center, iq_units_per_count=scale
    )
    if n < 4 or not np.isfinite(iq).all():
        raise ValueError("Need at least four finite complex samples.")
    power = float(np.mean(iq.real**2 + iq.imag**2))
    if not math.isfinite(power) or power <= 0:
        raise ValueError("Mean IQ power must be finite and positive.")
    record["mean_iq_power"] = power
    # The periodic Hann window keeps on-bin complex tones centered. Take the signed
    # frequency of the strongest bin without interpolation, resampling or LO correction.
    window = np.hanning(n + 1)[:-1]
    magnitudes = np.abs(np.fft.fft(iq * window))
    peak = float(magnitudes.max())
    if not math.isfinite(peak) or peak == 0 or np.count_nonzero(np.isclose(magnitudes, peak, rtol=1e-9, atol=0)) != 1:
        raise ValueError("No unique dominant spectral bin at the available FFT resolution.")
    bin_index = int(np.argmax(magnitudes))
    signed_bin = bin_index - n if 2 * bin_index >= n else bin_index
    record.update(peak_offset_hz=signed_bin * (rate / n), fft_bin_hz=rate / n)


def compare_sigmf_recordings(
    reference: str | Path,
    candidate: str | Path,
    *,
    carrier_hz: float,
    expected_gain_db: float | None = None,
    gain_tolerance_db: float = 0.25,
    max_peak_shift_hz: float | None = None,
) -> dict[str, Any]:
    """Compare all samples of two same-clock, same-tuning single-channel recordings.

    Inputs may be recording stems or paths to either member of a SigMF pair. IQ
    amplitudes must refer to a common digital unit. For ci16, both the value and
    unit convention of the count scale must be known; supply the positive
    `wannado:iq_units_per_count` global field and declare extension wannado 1.0.0. Quantities describe digital sample
    power and dominant-bin changes. They do not estimate absolute RF power, physical
    channel gain, acquisition timing, hardware calibration or simulation fidelity.
    """
    carrier = _number(carrier_hz, "carrier_hz")
    tolerance = _number(gain_tolerance_db, "gain_tolerance_db")
    gain = None if expected_gain_db is None else _number(expected_gain_db, "expected_gain_db")
    shift = None if max_peak_shift_hz is None else _number(max_peak_shift_hz, "max_peak_shift_hz")
    if carrier <= 0 or tolerance < 0 or (shift is not None and shift < 0):
        raise ValueError("Carrier must be positive and margins must be nonnegative.")
    errors: list[str] = []
    observations: dict[str, dict[str, Any]] = {"reference": {}, "candidate": {}}
    for role, path in (("reference", reference), ("candidate", candidate)):
        try:
            _measure(path, observations[role])
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"{role}: {exc}")
    ref, cand = observations["reference"], observations["candidate"]
    metrics: dict[str, float | int] = {}
    if not errors:
        if ref["sample_rate_hz"] != cand["sample_rate_hz"]:
            errors.append("Sample rates differ.")
        if ref["center_frequency_hz"] != carrier or cand["center_frequency_hz"] != carrier:
            errors.append("Center frequencies must both equal the nominal carrier_hz.")
        if ref["sample_count"] != cand["sample_count"]:
            errors.append("Recording sample counts differ.")
    if not errors:
        gain_db = 10 * (math.log10(cand["mean_iq_power"]) - math.log10(ref["mean_iq_power"]))
        shift_hz = cand["peak_offset_hz"] - ref["peak_offset_hz"]
        metrics.update(compared_samples=ref["sample_count"], gain_db=gain_db, peak_shift_hz=shift_hz)
        if gain is not None and abs(gain_db - gain) > tolerance:
            errors.append("Measured digital power gain falls outside the specified interval.")
        if shift is not None and abs(shift_hz) > shift:
            errors.append("Dominant-bin shift exceeds the specified limit.")
    return {
        "schema_version": "wce.sigmf_comparison.v1",
        "passed": not errors,
        "errors": errors,
        **observations,
        "metrics": metrics,
        "protocol": {
            "carrier_hz": carrier,
            "expected_gain_db": gain,
            "gain_tolerance_db": tolerance,
            "max_peak_shift_hz": shift,
            "power_units": "common_digital_iq_units_squared",
            "peak_estimator": "full-record periodic-Hann FFT, unique strongest signed baseband bin",
        },
    }
