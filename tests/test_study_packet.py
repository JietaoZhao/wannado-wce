import hashlib
import hmac
import json
from dataclasses import replace

import pytest

from wannado.wce.audit.verify_gate import verify_wce_target
from wannado.wce.intake.archetypes import build_wce_archetype
from wannado.wce.intake.spec import WCESpec
from wannado.wce.reporter.env_reporter import export_citations
from wannado.wce.reporter.study_packet import write_study_packet


@pytest.fixture(scope="module")
def execution():
    spec = build_wce_archetype(problem_name="Lab <north>")
    report = verify_wce_target(wce_spec=spec, blocks=["tr38901_uma_umi_rma"],
                               seeds=(11, 17, 23), run_3gpp_calibration=True)
    return spec, {"schema_version": "wannado.wce.study.v1", "passed": report.passed, "spec": spec.to_dict(),
                  "protocol": {"seeds": [11, 17, 23]}, "reference_gate": report.to_dict(),
                  "expert_channel": None, "inputs": {}}


def test_delivered_packet_survives_move_and_authenticates_all_files(execution, tmp_path):
    spec, evidence = execution
    paths = write_study_packet(evidence, spec, tmp_path / "sender" / "new", signing_key="secret")
    handoff = tmp_path / "recipient"
    paths["json"].parent.rename(handoff)
    manifest = json.loads((handoff / "manifest.json").read_bytes())
    signed = {k: manifest[k] for k in ("schema_version", "files")}
    raw = json.dumps(signed, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert hmac.compare_digest(hmac.digest(b"secret", raw, "sha256").hex(), manifest["hmac_sha256"])
    assert manifest["payload_sha256"] == hashlib.sha256(raw).hexdigest()
    assert {p.name for p in handoff.iterdir()} == {"manifest.json", *manifest["files"]}
    for name, digest in manifest["files"].items():
        assert digest == hashlib.sha256((handoff / name).read_bytes()).hexdigest()
    study = json.loads((handoff / "study.json").read_text())
    assert study["reference_gate"]["calibration_report"]["num_checks"] == 7
    assert WCESpec.load(handoff / "wce_spec.json").to_dict() == spec.to_dict()
    assert "&lt;north&gt;" in (handoff / "review.html").read_text()
    assert "Annex A" in (handoff / "review.html").read_text()
    assert export_citations(["itur_p676"]) in (handoff / "references.bib").read_text()
    assert "\\cite{3gpp_tr38901}" in (handoff / "table1.tex").read_text()


def test_invalid_inputs_and_existing_output_are_preserved(execution, tmp_path):
    spec, evidence = execution
    dest = tmp_path / "original"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        write_study_packet(evidence, spec, dest)
    assert not list(dest.iterdir())
    with pytest.raises(ValueError, match="differ"):
        write_study_packet(evidence, replace(spec, carrier_fc_ghz=20), tmp_path / "invalid")
    with pytest.raises(ValueError, match="failed gate"):
        write_study_packet({**evidence, "passed": True, "expert_channel": {"passed": False}}, spec, tmp_path / "bad")
    assert list(tmp_path.iterdir()) == [dest]
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        write_study_packet(evidence, spec, link)
    assert link.is_symlink()


def test_stationary_channel_and_expert_authored_citation(execution, tmp_path):
    spec, evidence = execution
    row = replace(spec.parameter_provenance[0], authority_id="lab", citation_key="lab%comment")
    static = replace(spec, max_speed_mps=0.0, parameter_provenance=[row])
    paths = write_study_packet({**evidence, "spec": static.to_dict()}, static, tmp_path / "stationary")
    assert json.loads(paths["spec"].read_bytes())["derived_physics"]["coherence_time_ms"] == "unbounded"
    assert json.loads(paths["manifest"].read_bytes())["hmac_sha256"] is None
    assert "lab%comment" in paths["html"].read_text()
    assert "lab%comment" not in paths["tex"].read_text()
    assert "lab%comment" not in paths["bib"].read_text()


def test_handwritten_table_and_stale_attribution_follow_delivered_spec(execution, tmp_path):
    spec, evidence = execution
    manual = replace(spec, num_tx=6, num_rx=3, bandwidth_hz=12e6, parameter_provenance=[])
    for label, item in (("manual", manual), ("partially-edited", replace(manual, parameter_provenance=[
            replace(spec.parameter_provenance[0], parameter="num_tx", value=8, unit="ports",
                    plain_meaning="Obsolete array count"),
            replace(spec.parameter_provenance[0], parameter="bandwidth_hz", value=12e6, unit="Hz",
                    plain_meaning="Occupied bandwidth"), spec.parameter_provenance[0]]))):
        paths = write_study_packet({**evidence, "spec": item.to_dict()}, item, tmp_path / label)
        table = paths["tex"].read_text()
        assert "Transmit ports & 6 ports & expert-declared" in table
        assert "Receive ports & 3 ports & expert-declared" in table
        assert "12.0 MHz" in table and "3.5 GHz" in table
        assert "Obsolete array count" not in table
        assert "Table I. System parameters" in paths["html"].read_text()
        if label == "partially-edited":
            bw = next(line for line in table.splitlines() if "Occupied bandwidth" in line)
            assert "\\cite{3gpp_tr38901}" in bw and "12.0 MHz" in bw
