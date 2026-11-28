import hashlib
import json
import platform
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from wannado.wce.intake.archetypes import build_wce_archetype
from wannado.wce.reporter.study_packet import compare_study_packets, verify_study_packet, write_study_packet
from wannado.wce.workspace import example_channel, expert_study


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    root = tmp_path_factory.mktemp("study-inputs")
    spec = build_wce_archetype()
    template = Path(example_channel.__file__)
    alternative = root / "alternative.py"
    alternative.write_text(template.read_text().replace("return (x @", "return 0.5 * (x @"))
    studies = []
    for model in (template, alternative):
        run = expert_study.run_expert_study(spec, channel_path=model, seeds=(11, 17, 23), training_steps=2)
        run["inputs"].setdefault("assets", {})
        run["inputs"].setdefault("runtime", {
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            "packages": {"torch": torch.__version__},
            "wce_source_sha256": hashlib.sha256(Path(expert_study.__file__).read_bytes()).hexdigest(),
        })
        assert run["passed"]
        studies.append(run)
    return spec, studies


def test_packet_comparison_uses_measured_gain_and_beam_by_seed(measured, tmp_path):
    spec, studies = measured
    folders = [tmp_path / "before", tmp_path / "after"]
    for study, folder in zip(studies, folders, strict=True):
        write_study_packet(study, spec, folder, signing_key=b"ship")
    moved = tmp_path / "moved"
    folders[0].rename(moved)
    verified = verify_study_packet(moved, signing_key=b"ship")
    assert verified["passed"] and verified["authenticated"] and verified["study_passed"]
    comp = compare_study_packets(moved, folders[1], signing_key="ship")
    assert comp["passed"], comp["errors"]
    assert comp["baseline_passed"] and comp["candidate_passed"]
    for field in ("power_gain", "initial_rx_power", "final_rx_power"):
        items = [m for m in comp["metrics"] if m["metric"] == field]
        assert [r["seed"] for r in items] == [11, 17, 23]
        for r in items:
            assert r["candidate"] == pytest.approx(r["baseline"] / 4, rel=1e-5)
            assert r["delta"] == pytest.approx(-.75 * r["baseline"], rel=1e-5)
            assert "linear" in r["unit"]


@pytest.mark.parametrize("change", ["unsigned", "wrong-key", "no-key", "tamper", "missing", "extra", "symlink",
                                     "manipulated-inventory", "duplicate-key"])
def test_signature_downgrade_and_modified_packet_rejected(change, measured, tmp_path):
    spec, studies = measured
    folder = tmp_path / "packet"
    paths = write_study_packet(studies[0], spec, folder, signing_key="fixture")
    key = "fixture"
    if change == "unsigned":
        obj = json.loads(paths["manifest"].read_bytes())
        obj["hmac_sha256"] = None
        paths["manifest"].write_text(json.dumps(obj))
    elif change == "wrong-key":
        key = "other"
    elif change == "no-key":
        key = None
    elif change == "tamper":
        paths["tex"].write_text("modified")
    elif change == "missing":
        paths["spec"].unlink()
    elif change == "extra":
        (folder / "private.txt").write_text("extra")
    elif change == "symlink":
        paths["spec"].rename(tmp_path / "outside")
        paths["spec"].symlink_to(tmp_path / "outside")
    elif change == "manipulated-inventory":
        obj = json.loads(paths["manifest"].read_bytes())
        obj["files"]["../outside"] = obj["files"].pop("table1.tex")
        paths["manifest"].write_text(json.dumps(obj))
    elif change == "duplicate-key":
        raw = paths["manifest"].read_text()
        paths["manifest"].write_text('{"files": {},' + raw[1:])
    result = verify_study_packet(folder, signing_key=key)
    assert not result["passed"] and not result["authenticated"]
    assert result["errors"]


@pytest.mark.parametrize("change", ["old-runtime", "asset", "runtime", "seeds", "missing-run", "hold"])
def test_incompatible_or_failed_comparison_has_no_metric_claims(change, measured, tmp_path):
    spec, studies = measured
    old, new = deepcopy(studies)
    if change == "old-runtime":
        del old["inputs"]["runtime"]
        del new["inputs"]["runtime"]
    elif change == "asset":
        new["inputs"]["assets"]["coefficients"] = "a" * 64
    elif change == "runtime":
        new["inputs"]["runtime"]["python"] = "other"
    elif change == "seeds":
        new["protocol"]["seeds"] = [11, 17, 19]
    elif change == "missing-run":
        new["beam_training"]["runs"].pop()
    elif change == "hold":
        for run in (old, new):
            run["passed"] = False
            run["reference_gate"].update(passed=False, red_flags=["unresolved calibration"])
            run["reference_gate"]["checks"]["calibration_3gpp_ok"] = False
    for name, study in (("old", old), ("new", new)):
        write_study_packet(study, spec, tmp_path / name)
    result = compare_study_packets(tmp_path / "old", tmp_path / "new")
    assert not result["passed"] and result["metrics"] == [] and result["errors"]
    if change == "old-runtime":
        assert verify_study_packet(tmp_path / "old")["passed"]
    if change == "hold":
        assert result["compatible"] and result["baseline_passed"] is False and result["candidate_passed"] is False


def test_capture_reference_identity_and_measured_deltas(measured, tmp_path):
    import numpy as np

    from wannado.wce.rf.sigmf_compare import compare_sigmf_recordings
    from wannado.wce.rf.sigmf_io import write_sigmf_recording

    spec, (template, _) = measured
    carrier = spec.carrier_fc_ghz * 1e9
    tone = np.exp(2j * np.pi * 5 * np.arange(64) / 64)
    for name, signal in (("tone", tone), ("half", tone * .5), ("other", tone * .2)):
        write_sigmf_recording(signal, tmp_path / name, center_freq_hz=carrier, sample_rate_hz=64e3)
    for label, ref, variant in (("base", "tone", "tone"), ("candidate", "tone", "half"), ("other-ref", "other", "half")):
        data = deepcopy(template)
        data["capture_comparison"] = compare_sigmf_recordings(tmp_path / ref, tmp_path / variant, carrier_hz=carrier)
        assert data["capture_comparison"]["passed"]
        packet = write_study_packet(data, spec, tmp_path / label)
        assert "Spectral peak shift (Hz)" in packet["html"].read_text()
    comparison = compare_study_packets(tmp_path / "base", tmp_path / "candidate")
    assert comparison["passed"], comparison["errors"]
    [gain] = [v for v in comparison["metrics"] if v["metric"] == "gain_db"]
    assert gain["delta"] == pytest.approx(-6.0205999) and gain["unit"] == "dB"
    assert not compare_study_packets(tmp_path / "base", tmp_path / "other-ref")["compatible"]
