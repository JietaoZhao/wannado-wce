"""Write portable, offline wireless study packets from executed measurements."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import tempfile
from dataclasses import replace
from html import escape
from pathlib import Path
from typing import Any

from wannado.wce.catalog.build_catalog import load_catalog
from wannado.wce.core.provenance import MECHANISM_PROVENANCE, STANDARDS_PROVENANCE
from wannado.wce.core.types import ParamProvenance
from wannado.wce.intake.spec import WCESpec
from wannado.wce.reporter.env_reporter import export_citations

STUDY_SCHEMA = "wannado.wce.study.v1"
MANIFEST_SCHEMA = "wannado.wce.study.manifest.v1"
PACKET_FILES = {
    "json": "study.json",
    "spec": "wce_spec.json",
    "html": "review.html",
    "tex": "table1.tex",
    "bib": "references.bib",
    "manifest": "manifest.json",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _json_file(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"


def _spec_dict(spec: WCESpec) -> dict[str, Any]:
    payload = spec.to_dict()
    # The zero-Doppler limit is physical infinity. JSON has no infinite numeric literal.
    if spec.max_speed_mps == 0 and payload["derived_physics"]["coherence_time_ms"] == math.inf:
        payload["derived_physics"]["coherence_time_ms"] = "unbounded"
    return payload


# Canonical WCESpec units. The displayed bandwidth uses MHz for readability.
_TABLE_FIELDS = {
    "carrier_fc_ghz": ("Carrier frequency", "GHz"), "bandwidth_hz": ("RF bandwidth", "MHz"),
    "num_tx": ("Transmit ports", "ports"), "num_rx": ("Receive ports", "ports"),
    "tx_power_dbm": ("Transmit power", "dBm"), "noise_figure_db": ("Receiver noise figure", "dB"),
    "numerology_mu": ("OFDM numerology index", "enum"), "slot_duration_ms": ("Slot duration", "ms"),
    "aperture_m": ("Array aperture", "m"), "min_tx_rx_distance_m": ("Minimum link distance", "m"),
    "max_speed_mps": ("Maximum speed", "m/s"), "csi_assumption": ("CSI assumption", "enum"),
    "traffic_model": ("Traffic model", "enum"), "topology_type": ("Topology", "enum"),
    "num_ris_elements": ("RIS elements", "elements"), "ris_phase_bits": ("RIS phase resolution", "bits"),
    "ntn_orbit_altitude_km": ("Orbit altitude", "km"), "ntn_elevation_deg": ("Satellite elevation", "deg"),
    "uav_altitude_m": ("UAV altitude", "m"),
}
_TABLE_ALIASES = {"orbit_altitude_km": "ntn_orbit_altitude_km", "elevation_deg": "ntn_elevation_deg",
                  "ris_elements": "num_ris_elements"}
_FREQUENCY_HZ = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}


def _matches_spec(row: ParamProvenance, key: str, current: Any, unit: str, spec: WCESpec) -> bool:
    provided = row.unit.casefold()
    if key == "numerology_mu" and row.value == f"{current} (slot={spec.slot_duration_ms} ms)":
        return True
    if isinstance(current, str):
        def normalized(value: Any) -> str:
            return "".join(c for c in str(value).casefold() if c.isalnum())
        return normalized(current) == normalized(row.value)
    try:
        old = float(row.value)
    except (TypeError, ValueError):
        return False
    if key in ("carrier_fc_ghz", "bandwidth_hz") and provided in _FREQUENCY_HZ:
        old *= _FREQUENCY_HZ[provided] / _FREQUENCY_HZ[unit.casefold()]
    elif key in ("num_tx", "num_rx") and provided in {"ports", "antennas", "elements", "dimensionless", ""}:
        pass
    elif provided != unit.casefold():
        return False
    return math.isclose(old, current, rel_tol=1e-12, abs_tol=0.0)


def _table_rows(spec: WCESpec) -> list[ParamProvenance]:
    previous = {_TABLE_ALIASES.get(row.parameter, row.parameter): row for row in spec.parameter_provenance}
    special = {"num_ris_elements": bool(spec.num_ris_elements or spec.ris_phase_bits),
               "ris_phase_bits": bool(spec.num_ris_elements or spec.ris_phase_bits),
               "ntn_orbit_altitude_km": "ntn_leo_satellite" in spec.blocks_selected,
               "ntn_elevation_deg": "ntn_leo_satellite" in spec.blocks_selected,
               "uav_altitude_m": "uav_air_to_ground" in spec.blocks_selected}
    rows = []
    for key, (label, unit) in _TABLE_FIELDS.items():
        row = previous.pop(key, None)
        if row is None and not special.get(key, True):
            continue
        current = getattr(spec, key)
        if key == "bandwidth_hz":
            current /= 1e6
        if row is not None and _matches_spec(row, key, current, unit, spec):
            rows.append(replace(row, value=current, unit=unit))
        else:
            rows.append(ParamProvenance(key, current, unit, label, "expert-declared", "WCESpec", "",
                                        "Value recorded in the delivered expert specification."))
    # Extra scientific parameters are supplied by the expert or an archetype.
    for name, row in previous.items():
        if name.startswith("module[") and name.endswith("]") and name[7:-1] not in spec.blocks_selected:
            continue
        if name == "rayleigh_distance_m":
            actual = spec.derived_physics_summary()[name]
            if row.unit == "m" and row.value in (actual, round(actual, 2)):
                row = replace(row, value=actual)
            else:
                row = ParamProvenance(name, actual, "m", "Rayleigh distance", "derived", "WCESpec", "",
                                      "Calculated from the current aperture and carrier.")
        rows.append(row)
    return rows


def _references(spec: WCESpec, report: dict[str, Any]) -> tuple[list[ParamProvenance], str, list[str]]:
    known = {k: v.citation.key for k, v in STANDARDS_PROVENANCE.items()}
    known.update({k: v.citation.key for k, v in MECHANISM_PROVENANCE.items()})
    ids = [sid for sid in spec.standard_ids if sid in known]
    blocks = {item["id"] for item in load_catalog()}
    ids.extend(bid for bid in report.get("rigor_reports", {}) if bid in blocks)
    if report.get("calibration_report"):
        ids.extend(("gpp_tr38901", "gpp_tr38811", "itur_p676"))
    provenance = []
    unverified = []
    for row in _table_rows(spec):
        source = known.get(row.authority_id)
        if source is not None:
            ids.append(row.authority_id)
        if row.citation_key and (source is None or source != row.citation_key):
            unverified.append(f"{row.parameter} ({row.citation_key})")
            row = replace(row, citation_key="")
        provenance.append(row)
    return provenance, export_citations(ids), unverified


def _cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, dict)):
        return escape(json.dumps(value, ensure_ascii=False, allow_nan=False))
    return escape(str(value))


def _rows(items: dict[str, Any]) -> str:
    return "".join(f'<tr><th scope="row">{_cell(k)}</th><td>{_cell(v)}</td></tr>' for k, v in items.items())


def _review_html(study: dict[str, Any], unverified: list[str], table: list[ParamProvenance]) -> str:
    spec, gate = study["spec"], study["reference_gate"]
    expert = study.get("expert_channel")
    verdict = "PASS" if study["passed"] else "HOLD"
    sections = [
        f"<h1>{_cell(spec['problem_name'])}</h1><p><strong>Study verdict · {verdict}</strong></p>",
        f"<p>{_cell(spec['goal_plain'])}</p>",
        f"<p>{_cell(study.get('experiment', ''))}</p>",
        ('<nav aria-label="Study files"><a href="study.json">Measurement record (JSON)</a> · '
        '<a href="wce_spec.json">Expert specification</a> · <a href="table1.tex">Table I (LaTeX)</a> · '
        '<a href="references.bib">Bibliography</a> · <a href="manifest.json">File manifest</a></nav>'),
        "<h2>Evaluation protocol</h2><table><caption>Recorded settings</caption>",
        _rows(study["protocol"]) + "</table>",
        "<h2>Expert channel</h2>",
    ]
    if expert is None:
        sections.append("<p>No external channel supplied.</p>")
    else:
        sections.append(f"<p>External channel verdict · <strong>{'PASS' if expert['passed'] else 'HOLD'}</strong></p>")
        sections.append("<table><caption>Mean squared magnitude per port and sample, in linear units</caption>"
                        "<thead><tr><th>Seed</th><th>Input power</th><th>Output power</th><th>Power gain</th>"
                        "<th>Verdict</th></tr></thead><tbody>")
        for run in expert["runs"]:
            metrics = run.get("metrics", {})
            cells = (run["seed"], metrics.get("input_power"), metrics.get("output_power"),
                     metrics.get("power_gain"), "PASS" if run["passed"] else "HOLD")
            sections.append("<tr>" + "".join(f"<td>{_cell(v) if v is not None else '—'}</td>" for v in cells) + "</tr>")
        sections.append("</tbody></table><details><summary>Gradient checks and run details</summary><pre>"
                        + escape(_json_file(expert)) + "</pre></details>")
    beam = study.get("beam_training")
    if beam:
        sections.append("<h2>Expert beam training</h2><table><caption>Received power on each study seed, "
                        "in linear simulation units</caption><thead><tr><th>Seed</th><th>Initial power</th>"
                        "<th>Final power</th><th>Steps</th><th>Verdict</th></tr></thead><tbody>")
        for run in beam["runs"]:
            cells = (run["seed"], run.get("initial_rx_power"), run.get("final_rx_power"),
                     run.get("steps"), "PASS" if run["passed"] else "HOLD")
            sections.append("<tr>" + "".join(f"<td>{_cell(v) if v is not None else '—'}</td>" for v in cells) + "</tr>")
        sections.append("</tbody></table>")
    capture = study.get("capture_comparison")
    if capture:
        sections.append("<h2>External capture comparison</h2><p>Capture verdict · <strong>"
                        + ("PASS" if capture["passed"] else "HOLD") + "</strong></p>")
        labels = {"compared_samples": "Compared samples", "gain_db": "Relative power gain (dB)",
                  "peak_shift_hz": "Spectral peak shift (Hz)"}
        sections.append("<table><caption>Recorded sample and spectrum measurements</caption>"
                        + _rows({labels.get(k, k): v for k, v in (capture.get("metrics") or {}).items()})
                        + "</table>")
        sections.extend(f"<p>{_cell(reason)}</p>" for reason in capture.get("errors", []))
    sections.extend(["<h2>Built-in reference gate</h2><p>Checks on the built-in reference blocks.</p>",
                     "<table><caption>Check outcomes</caption>",
                     _rows({k: "PASS" if v else "FAIL" for k, v in gate["checks"].items()}) + "</table>"])
    for flag in gate.get("red_flags", []) + gate.get("warnings", []):
        sections.append(f"<p>{_cell(flag)}</p>")
    sections.extend(["<h2>Derived physics</h2><table><caption>Expert specification</caption>",
                     _rows(spec["derived_physics"]) + "</table>", "<h2>Reference calibration</h2>"])
    cal = gate.get("calibration_report")
    if cal:
        sections.append("<p>Reference scenarios run with the library calibration suite.</p><table>"
                        "<caption>Measured values and library reference bounds</caption><thead><tr>"
                        + "".join(f'<th scope="col">{t}</th>' for t in
                                  ("Check", "Source", "Measured", "Range", "Verdict", "Detail")) + "</tr></thead><tbody>")
        for c in cal["checks"]:
            calibration_cells = (c["check_id"], c["standard_ref"], c["measured_value"], c["expected_range"],
                     "PASS" if c["passed"] else "FAIL", c["detail"])
            sections.append("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in calibration_cells) + "</tr>")
        sections.append("</tbody></table>")
    else:
        sections.append("<p>No calibration measurements recorded.</p>")
    sections.append("<h2>Table I. System parameters</h2><table><caption>Values and their recorded sources</caption>"
                    "<thead><tr><th>Parameter</th><th>Value</th><th>Unit</th><th>Authority</th><th>Clause</th>"
                    "</tr></thead><tbody>")
    for row in table:
        columns = (row.plain_meaning, row.value, row.unit, row.authority_id, row.authority_section)
        sections.append("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in columns) + "</tr>")
    sections.append("</tbody></table>")
    if unverified:
        sections.append("<h2>Unverified parameter citations omitted from Table I</h2><ul>"
                        + "".join(f"<li>{_cell(v)}</li>" for v in unverified) + "</ul>")
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wireless study review</title><style>
body{font:1rem/1.55 Inter,system-ui,sans-serif;color:#172f40;background:#fff;max-width:68rem;margin:auto;padding:2rem}
h1,h2{line-height:1.2}nav{padding:1rem 0}a{color:#07517a}table{border-collapse:collapse;width:100%}
caption,th{text-align:left}caption{font-weight:600;margin:.5rem 0}td,th{padding:.45rem;border-bottom:1px solid #bac5cb}
td,th,pre{overflow-wrap:anywhere}pre{white-space:pre-wrap;font-size:.85rem}h2{margin-top:2rem}
@media(max-width:45rem){body{padding:1rem}table{display:block;overflow-x:auto}}
</style></head><body><main>""" + "\n".join(sections) + "</main></body></html>\n"


def write_study_packet(
    evidence: dict[str, Any], spec: WCESpec, out_dir: str | Path, *, signing_key: str | bytes | None = None,
) -> dict[str, Path]:
    """Publish a complete packet into a new directory. Existing packets are immutable."""
    target = Path(out_dir)
    if os.path.lexists(target):
        raise FileExistsError(f"Study output already exists: {target}")
    if evidence.get("schema_version") != STUDY_SCHEMA or not isinstance(evidence.get("passed"), bool):
        raise ValueError("Expected a versioned study with a boolean verdict.")
    study_spec = _spec_dict(spec)
    if "spec" in evidence and evidence["spec"] != spec.to_dict() and evidence["spec"] != study_spec:
        raise ValueError("Study evidence and supplied WCESpec differ.")
    study = {**evidence, "spec": study_spec}
    gate = study.get("reference_gate")
    expert = study.get("expert_channel")
    if not isinstance(study.get("protocol"), dict) or not isinstance(gate, dict) or type(gate.get("passed")) is not bool:
        raise ValueError("Study requires an evaluation protocol and a reference gate verdict.")
    if expert is not None and (not isinstance(expert, dict) or type(expert.get("passed")) is not bool):
        raise ValueError("Missing expert channel verdict.")
    beam = study.get("beam_training")
    if beam is not None and (not isinstance(beam, dict) or type(beam.get("passed")) is not bool):
        raise ValueError("Missing beam-training verdict.")
    capture = study.get("capture_comparison")
    if capture is not None and (not isinstance(capture, dict) or type(capture.get("passed")) is not bool):
        raise ValueError("Missing capture verdict.")
    if study["passed"] and any(r is not None and not r["passed"] for r in (gate, expert, beam, capture)):
        raise ValueError("A passing study cannot contain a failed gate.")
    key = signing_key.encode() if isinstance(signing_key, str) else signing_key
    if key == b"":
        raise ValueError("The signing key must contain at least one byte.")
    table_rows, bib, unverified = _references(spec, gate)
    table = replace(spec, parameter_provenance=table_rows).format_system_parameter_table_tex()
    contents = {"json": _json_file(study), "spec": _json_file(study_spec), "tex": table,
                "bib": bib + ("\n" if bib else ""), "html": _review_html(study, unverified, table_rows)}
    hashes = {PACKET_FILES[k]: hashlib.sha256(v.encode()).hexdigest() for k, v in contents.items()}
    body = {"schema_version": MANIFEST_SCHEMA, "files": hashes}
    canonical = _canonical(body)
    contents["manifest"] = _json_file({**body, "payload_sha256": hashlib.sha256(canonical).hexdigest(),
                                       "hmac_sha256": hmac.new(key, canonical, hashlib.sha256).hexdigest()
                                       if key is not None else None})
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".wce-stage-") as staging:
        packet = Path(staging) / "packet"
        packet.mkdir()
        for role, content in contents.items():
            (packet / PACKET_FILES[role]).write_bytes(content.encode("utf-8"))
        if os.path.lexists(target):
            raise FileExistsError(f"Study output already exists: {target}")
        packet.rename(target)
    return {role: target / name for role, name in PACKET_FILES.items()}


def _read_json(data: bytes) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON field: {key}")
            obj[key] = value
        return obj

    obj = json.loads(data.decode("utf-8"), object_pairs_hook=reject_duplicates)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object.")
    _canonical(obj)  # Reject infinities and NaNs throughout the decoded payload.
    return obj


def _seed_runs(section: dict[str, Any], seeds: list[int], name: str) -> dict[int, dict[str, Any]]:
    rows = section.get("runs")
    if not isinstance(rows, list) or len(rows) != len(seeds):
        raise ValueError(f"Incomplete per-seed evidence in {name}.")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("seed")) is not int or type(row.get("passed")) is not bool:
            raise ValueError(f"Invalid seed or verdict in {name}.")
        indexed[row["seed"]] = row
    if set(indexed) != set(seeds):
        raise ValueError(f"Per-seed identities differ from the study protocol in {name}.")
    if section.get("passed") is not all(row["passed"] for row in rows):
        raise ValueError(f"Per-seed verdicts disagree with {name}.")
    return indexed


def _digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _measured_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_study(study: dict[str, Any], spec: dict[str, Any]) -> None:
    if not isinstance(study.get("inputs"), dict):
        raise TypeError("Study inputs must be a JSON object.")
    if study.get("schema_version") != STUDY_SCHEMA or _canonical(study.get("spec")) != _canonical(spec):
        raise ValueError("Study schema or separate specification differs.")
    seeds = study["protocol"]["seeds"]
    if (not isinstance(seeds, list) or len(seeds) < 3 or any(type(s) is not int or s < 0 for s in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Study protocol needs at least three distinct integer seeds.")
    gate = study["reference_gate"]
    if type(gate.get("passed")) is not bool or not isinstance(gate.get("checks"), dict) or not gate["checks"]:
        raise ValueError("Missing reference gate checks.")
    if any(type(v) is not bool for v in gate["checks"].values()) or (gate["passed"] and not all(gate["checks"].values())):
        raise ValueError("Invalid reference gate verdict.")
    children = [gate["passed"]]
    expert = study.get("expert_channel")
    if expert is not None:
        expert_rows = _seed_runs(expert, seeds, "expert channel")
        for row in expert_rows.values():
            if row["passed"] and not all(_measured_number(row["metrics"].get(k))
                                         for k in ("input_power", "output_power", "power_gain")):
                raise ValueError("Missing expert channel power measurements.")
        if not _digest(expert.get("source_sha256")):
            raise ValueError("Missing expert channel source digest.")
        if (_canonical(expert["protocol"]["seeds"]) != _canonical(seeds)
                or expert.get("schema_version") != "wce.expert_channel.v1"
                or expert["source_sha256"] != study["inputs"]["channel_sha256"]):
            raise ValueError("Expert channel identity or seed protocol differs.")
        children.append(expert["passed"])
    beam = study.get("beam_training")
    steps = study["protocol"].get("training_steps", 0)
    if beam is not None:
        if expert is None or not steps:
            raise ValueError("Beam evidence has no matching experiment protocol.")
        rows = _seed_runs(beam, seeds, "beam training")
        if any(row.get("steps") != steps for row in rows.values() if row["passed"]):
            raise ValueError("Beam step counts differ from the study protocol.")
        for row in rows.values():
            if row["passed"] and not all(_measured_number(row.get(k)) for k in ("initial_rx_power", "final_rx_power")):
                raise ValueError("Missing beam power measurements.")
        children.append(beam["passed"])
    elif steps and (expert is None or expert["passed"]):
        raise ValueError("Missing beam experiment for requested training steps.")
    capture = study.get("capture_comparison")
    if capture is not None:
        if capture.get("schema_version") != "wce.sigmf_comparison.v1" or type(capture.get("passed")) is not bool:
            raise ValueError("Missing capture protocol or verdict.")
        if capture["passed"]:
            if not all(_digest(capture[record].get(key)) for record in ("reference", "candidate")
                       for key in ("meta_sha256", "data_sha256")):
                raise ValueError("Missing capture identities.")
            if not all(_measured_number(capture["metrics"].get(k)) for k in ("gain_db", "peak_shift_hz", "compared_samples")):
                raise ValueError("Missing captured spectrum measurements.")
        children.append(capture["passed"])
    if study.get("passed") is not all(children):
        raise ValueError("Study verdict disagrees with the executed gates.")


def _verified_study(
    directory: str | Path, signing_key: str | bytes | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    root = Path(directory)
    result: dict[str, Any] = {"schema_version": "wannado.wce.study.verify.v1", "passed": False, "signed": False,
                              "authenticated": False, "study_passed": None, "inputs": None, "errors": []}
    try:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Expected a packet directory.")
        if {p.name for p in root.iterdir()} != set(PACKET_FILES.values()):
            raise ValueError("Packet inventory differs: missing or unexpected files.")
        contents = {}
        for name in PACKET_FILES.values():
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular packet file: {name}")
            contents[name] = path.read_bytes()
        manifest = _read_json(contents["manifest.json"])
        if set(manifest) != {"schema_version", "files", "payload_sha256", "hmac_sha256"}:
            raise ValueError("Invalid manifest fields.")
        if manifest["schema_version"] != MANIFEST_SCHEMA:
            raise ValueError("Unsupported manifest schema version.")
        files = manifest["files"]
        if not isinstance(files, dict) or set(files) != set(contents) - {"manifest.json"}:
            raise ValueError("Manifest inventory differs from the required files.")
        canonical = _canonical({"schema_version": MANIFEST_SCHEMA, "files": files})
        if not hmac.compare_digest(hashlib.sha256(canonical).hexdigest(), manifest["payload_sha256"]):
            raise ValueError("Manifest digest mismatch.")
        signature = manifest["hmac_sha256"]
        result["signed"] = signature is not None
        if signing_key is not None:
            key = signing_key.encode() if isinstance(signing_key, str) else signing_key
            if not key or not isinstance(signature, str) or not hmac.compare_digest(
                    hmac.digest(key, canonical, "sha256").hex(), signature):
                raise ValueError("HMAC required: missing or invalid signature.")
        elif signature is not None:
            raise ValueError("A signing key is required to verify this signed packet.")
        for name, digest in files.items():
            if not hmac.compare_digest(hashlib.sha256(contents[name]).hexdigest(), digest):
                raise ValueError(f"File digest mismatch: {name}")
        study = _read_json(contents["study.json"])
        _check_study(study, _read_json(contents["wce_spec.json"]))
        result.update(passed=True, authenticated=signing_key is not None, study_passed=study["passed"], inputs=study["inputs"])
        return result, study
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        result["errors"].append(str(exc))
        return result, None


def verify_study_packet(directory: str | Path, *, signing_key: str | bytes | None = None) -> dict[str, Any]:
    """Validate the closed inventory, evidence consistency and optional shared-secret signature."""
    result, _ = _verified_study(directory, signing_key)
    return result


def _comparison_protocol(study: dict[str, Any]) -> dict[str, Any]:
    expert = study.get("expert_channel")
    capture = study.get("capture_comparison")
    inputs = study.get("inputs", {})
    runtime, assets = inputs.get("runtime"), inputs.get("assets")
    if not isinstance(runtime, dict) or not isinstance(assets, dict):
        raise TypeError("Missing runtime or supporting asset evidence for a paired comparison.")
    if (not all(isinstance(runtime.get(k), str) and runtime[k] for k in ("python", "system", "machine", "wce_source_sha256"))
            or not _digest(runtime.get("wce_source_sha256"))
            or not all(_digest(digest) for digest in assets.values())
            or not isinstance(runtime.get("packages"), dict) or not runtime["packages"]):
        raise ValueError("Incomplete runtime identities for a paired comparison.")
    protocol = {"runtime": runtime, "assets": assets, "spec": study["spec"], "protocol": study["protocol"], "experiment": study.get("experiment"),
                "expert_protocol": expert["protocol"] if expert is not None else None,
                "reference_blocks": sorted(study["reference_gate"]["checks"]),
                "rigor_blocks": sorted(study["reference_gate"].get("rigor_reports", {}))}
    if capture is not None:
        ref = capture["reference"]
        protocol["capture"] = {"protocol": capture["protocol"], "meta_sha256": ref["meta_sha256"],
                               "data_sha256": ref["data_sha256"]}
    return protocol


def compare_study_packets(
    baseline: str | Path, candidate: str | Path, *, signing_key: str | bytes | None = None,
) -> dict[str, Any]:
    """Compare measured quantities on matching study protocols, reporting candidate minus baseline."""
    result: dict[str, Any] = {"schema_version": "wannado.wce.study.comparison.v1", "passed": False,
                              "compatible": False, "baseline_passed": None, "candidate_passed": None,
                              "metrics": [], "errors": []}
    base_auth, a = _verified_study(baseline, signing_key)
    cand_auth, b = _verified_study(candidate, signing_key)
    for label, auth in (("baseline", base_auth), ("candidate", cand_auth)):
        result[f"{label}_passed"] = auth["study_passed"]
        result["errors"].extend(f"{label}: {error}" for error in auth["errors"])
    if a is None or b is None:
        return result
    try:
        first, second = _comparison_protocol(a), _comparison_protocol(b)
        differences = [k for k in sorted(set(first) | set(second)) if _canonical(first.get(k)) != _canonical(second.get(k))]
        if differences:
            raise ValueError("Incompatible study fields: " + ", ".join(differences))
        result["compatible"] = True
        if not a["passed"] or not b["passed"]:
            raise ValueError("Comparisons require passing baseline and candidate studies.")

        def add(seed: int | None, metric: str, unit: str, before: Any, after: Any) -> None:
            if type(before) not in (int, float) or type(after) not in (int, float):
                raise ValueError(f"Missing numeric values for {metric}.")
            delta = after - before
            if not math.isfinite(delta):
                raise ValueError(f"Non-finite difference for {metric}.")
            result["metrics"].append({"seed": seed, "metric": metric, "unit": unit,
                                      "baseline": before, "candidate": after, "delta": delta})

        seeds = a["protocol"]["seeds"]
        for section, fields in (("expert_channel", ("power_gain",)), ("beam_training", ("initial_rx_power", "final_rx_power"))):
            if a.get(section) is None:
                continue
            lhs = _seed_runs(a[section], seeds, section)
            rhs = _seed_runs(b[section], seeds, section)
            for seed in seeds:
                for field in fields:
                    before, after = lhs[seed], rhs[seed]
                    if section == "expert_channel":
                        before, after = before["metrics"], after["metrics"]
                    add(seed, field, "linear power ratio" if field == "power_gain" else "linear received power",
                        before[field], after[field])
        if a.get("capture_comparison") is not None:
            for field, unit in (("gain_db", "dB"), ("peak_shift_hz", "Hz")):
                add(None, field, unit, a["capture_comparison"]["metrics"][field], b["capture_comparison"]["metrics"][field])
        phy_a, phy_b = (s["reference_gate"].get("phy_validation") for s in (a, b))
        if phy_a and phy_b and phy_a.get("phy_applicable") and phy_b.get("phy_applicable"):
            for field in ("uncoded_ber", "coded_ber", "coded_bler"):
                add(seeds[0], f"reference_{field}", "fraction", phy_a[field], phy_b[field])
        if not result["metrics"]:
            raise ValueError("No supported measured quantities available.")
        result["passed"] = True
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        result["errors"].append(str(exc))
        result["metrics"] = []
    return result
