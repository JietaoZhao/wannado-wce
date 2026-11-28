"""Cryptographically Sealed WCE Verification Dossier & CI PR Regression Gate."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _get_git_provenance(cwd: str | Path = ".") -> dict[str, Any]:
    root = Path(cwd).resolve()
    info: dict[str, Any] = {"git_commit": None, "git_branch": None, "git_dirty": None}
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if sha.returncode == 0:
            info["git_commit"] = sha.stdout.strip()
        br = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if br.returncode == 0:
            info["git_branch"] = br.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if st.returncode == 0:
            info["git_dirty"] = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError) as exc:
        info["git_error"] = str(exc)
    return info


@dataclass
class WCEVerificationDossier:
    """Tamper-evident 3GPP/IMT-2030 physics & link-level verification evidence dossier."""

    schema_version: str
    generated_at_utc: str
    target_name: str
    target_mode: str
    overall_passed: bool
    git_provenance: dict[str, Any]
    checks: dict[str, bool]
    red_flags: list[str]
    wce_spec: dict[str, Any] | None = None
    phy_validation: dict[str, Any] | None = None
    harq_amc: dict[str, Any] | None = None
    calibration_report: dict[str, Any] | None = None
    regression_comparison: dict[str, Any] | None = None
    payload_sha256: str = ""
    hmac_sha256: str | None = None
    saved_paths: dict[str, str] = field(default_factory=dict)

    rigor_reports: dict[str, Any] | None = None
    composed_rigor: dict[str, Any] | None = None

    def body_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at_utc": self.generated_at_utc,
            "target_name": self.target_name,
            "target_mode": self.target_mode,
            "overall_passed": self.overall_passed,
            "git_provenance": self.git_provenance,
            "checks": self.checks,
            "red_flags": self.red_flags,
            "wce_spec": self.wce_spec,
            "phy_validation": self.phy_validation,
            "harq_amc": self.harq_amc,
            "calibration_report": self.calibration_report,
            "regression_comparison": self.regression_comparison,
            **({"rigor_reports": self.rigor_reports} if self.rigor_reports is not None else {}),
            **({"composed_rigor": self.composed_rigor} if self.composed_rigor is not None else {}),
        }

    def seal(self, signing_key: str | bytes | None = None) -> WCEVerificationDossier:
        """Compute canonical SHA-256 content digest and optional HMAC-SHA256 signature."""
        canon = _canonical_json(self.body_dict())
        self.payload_sha256 = hashlib.sha256(canon).hexdigest()
        if signing_key is not None:
            key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else signing_key
            self.hmac_sha256 = hmac.new(key_b, canon, hashlib.sha256).hexdigest()
        else:
            self.hmac_sha256 = None
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_markdown(self) -> str:
        verdict = "PASS" if self.overall_passed else "FAIL"
        lines = [
            f"# wannado-wce Verification Dossier ({verdict})",
            "",
            f"- **Generated (UTC)**: `{self.generated_at_utc}`",
            f"- **Target**: `{self.target_name}` (`{self.target_mode}`)",
            f"- **Payload SHA-256**: `{self.payload_sha256}`",
            f"- **HMAC-SHA256 Signed**: `{self.hmac_sha256 is not None}`",
            "",
            "## Gate Checks",
        ]
        for k, v in self.checks.items():
            lines.append(f"- `{k}`: {'OK' if v else 'FAIL'}")
        if self.red_flags:
            lines.append("\n## Red Flags")
            lines.extend(f"- `{rf}`" for rf in self.red_flags)
        return "\n".join(lines) + "\n"

    def save(self, out_dir: str | Path) -> dict[str, Path]:
        """Write ``wce_dossier.json`` and ``wce_dossier.md`` inside ``out_dir``."""
        root = Path(out_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if not self.payload_sha256:
            self.seal()
        json_p = root / "wce_dossier.json"
        md_p = root / "wce_dossier.md"
        self.saved_paths = {"json": str(json_p), "markdown": str(md_p)}
        json_p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        md_p.write_text(self.format_markdown(), encoding="utf-8")
        return {"json": json_p, "markdown": md_p}


def build_wce_dossier(
    verify_report: Any,
    *,
    wce_spec: Any = None,
    calibration_report: Any = None,
    harq_result: Any = None,
    regression_comparison: dict[str, Any] | None = None,
    signing_key: str | bytes | None = None,
    cwd: str | Path = ".",
) -> WCEVerificationDossier:
    """Build and cryptographically seal a WCE verification evidence dossier."""
    rep = verify_report.to_dict() if hasattr(verify_report, "to_dict") else dict(verify_report)
    spec_dict = wce_spec.to_dict() if hasattr(wce_spec, "to_dict") else wce_spec
    cal_dict = calibration_report.to_dict() if hasattr(calibration_report, "to_dict") else calibration_report
    harq_dict = harq_result.to_dict() if hasattr(harq_result, "to_dict") else harq_result

    if not isinstance(rep.get("passed"), bool):
        raise TypeError("Verification report requires a boolean passed field.")
    checks = rep.get("checks", {})
    red_flags = rep.get("red_flags", [])
    if not isinstance(checks, dict) or not all(isinstance(v, bool) for v in checks.values()):
        raise TypeError("Verification checks must be a mapping of boolean outcomes.")
    if not isinstance(red_flags, list) or not all(isinstance(flag, str) for flag in red_flags):
        raise TypeError("Verification red flags must be a list of strings.")
    if rep["passed"] and (not all(checks.values()) or red_flags):
        raise ValueError("A passing verdict contradicts failed checks or recorded red flags.")
    dossier = WCEVerificationDossier(
        schema_version="wce.dossier.v1",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        target_name=str(rep.get("target_name", "unknown")),
        target_mode=str(rep.get("target_mode", "unknown")),
        overall_passed=rep["passed"],
        git_provenance=_get_git_provenance(cwd),
        rigor_reports=rep.get("rigor_reports"),
        composed_rigor=rep.get("composed_rigor"),
        checks=dict(checks),
        red_flags=list(red_flags),
        wce_spec=spec_dict,
        phy_validation=rep.get("phy_validation"),
        harq_amc=harq_dict or rep.get("harq_amc"),
        calibration_report=cal_dict or rep.get("calibration_report"),
        regression_comparison=regression_comparison or rep.get("regression_comparison"),
    )
    return dossier.seal(signing_key=signing_key)


def verify_wce_dossier_integrity(
    dossier_or_path: WCEVerificationDossier | dict[str, Any] | str | Path,
    *,
    signing_key: str | bytes | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 content hash and optional HMAC-SHA256 signature on a saved WCE dossier."""
    invalid = {"valid": False, "sha256_valid": False, "hmac_valid": False if signing_key is not None else None}
    try:
        if isinstance(dossier_or_path, (str, Path)):
            raw = json.loads(Path(dossier_or_path).read_text(encoding="utf-8"))
        elif isinstance(dossier_or_path, WCEVerificationDossier):
            raw = dossier_or_path.to_dict()
        else:
            raw = dossier_or_path
    except (OSError, ValueError):
        return invalid
    if not isinstance(raw, dict) or not isinstance(raw.get("overall_passed"), bool):
        return invalid

    body = {
        "schema_version": raw.get("schema_version"),
        "generated_at_utc": raw.get("generated_at_utc"),
        "target_name": raw.get("target_name"),
        "target_mode": raw.get("target_mode"),
        "overall_passed": raw.get("overall_passed"),
        "git_provenance": raw.get("git_provenance"),
        "checks": raw.get("checks"),
        "red_flags": raw.get("red_flags"),
        "wce_spec": raw.get("wce_spec"),
        "phy_validation": raw.get("phy_validation"),
        "harq_amc": raw.get("harq_amc"),
        "calibration_report": raw.get("calibration_report"),
        "regression_comparison": raw.get("regression_comparison"),
    }
    # Historical v1 archives omit these optional fields from their signed body.
    for key in ("rigor_reports", "composed_rigor"):
        if raw.get(key) is not None:
            body[key] = raw[key]
    canon = _canonical_json(body)
    expected_sha = hashlib.sha256(canon).hexdigest()
    digest = raw.get("payload_sha256")
    sha_ok = isinstance(digest, str) and digest.isascii() and hmac.compare_digest(digest, expected_sha)

    hmac_ok: bool | None = None
    if signing_key is not None:
        sig = raw.get("hmac_sha256")
        if not isinstance(sig, str) or not sig.isascii():
            hmac_ok = False
        else:
            key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else signing_key
            expected_hmac = hmac.new(key_b, canon, hashlib.sha256).hexdigest()
            hmac_ok = hmac.compare_digest(sig, expected_hmac)

    return {
        "valid": bool(sha_ok and (hmac_ok is not False)),
        "sha256_valid": sha_ok,
        "hmac_valid": hmac_ok,
    }


def _kpi_evidence(rep: dict[str, Any]) -> dict[str, tuple[str, Any]]:
    evidence: dict[str, tuple[str, Any]] = {}
    def add_rigor(key: str, item: Any) -> None:
        if not isinstance(item, dict):
            raise TypeError(f"Invalid rigor evidence for {key}.")
        name = item.get("primary_metric_name", "")
        if not isinstance(name, str):
            raise TypeError(f"Invalid primary metric name for {key}.")
        evidence[key] = (name, (item.get("seed_stats") or {}).get("mean"))

    if rep.get("composed_rigor") is not None:
        add_rigor("composed", rep["composed_rigor"])
    for block, item in (rep.get("rigor_reports") or {}).items():
        add_rigor(f"block:{block}", item)
    phy = rep.get("phy_validation")
    if phy is not None and phy.get("phy_applicable") is not False:
        for key in ("coded_bler", "evm_pct"):
            evidence[key] = (key, phy.get(key))
    harq = rep.get("harq_amc")
    if harq is not None:
        evidence["residual_bler"] = ("residual_bler", harq.get("residual_bler"))
    return evidence


def compare_wce_verdicts(
    baseline_or_path: dict[str, Any] | str | Path,
    current_report: Any,
    *,
    max_se_drop_pct: float = 5.0,
    max_bler_increase: float = 0.03,
    max_evm_increase_pct: float = 3.0,
) -> dict[str, Any]:
    """Compare current WCE verify verdict against a baseline JSON/dict to catch PR regressions."""
    if isinstance(baseline_or_path, (str, Path)):
        base = json.loads(Path(baseline_or_path).read_text(encoding="utf-8"))
    else:
        base = baseline_or_path.to_dict() if hasattr(baseline_or_path, "to_dict") else dict(baseline_or_path)
    cur = current_report.to_dict() if hasattr(current_report, "to_dict") else dict(current_report)

    if not all(math.isfinite(v) and v >= 0 for v in (max_se_drop_pct, max_bler_increase, max_evm_increase_pct)):
        raise ValueError("Regression tolerances must be finite and nonnegative.")
    regressions: list[str] = []
    try:
        b_values, c_values = _kpi_evidence(base), _kpi_evidence(cur)
    except (TypeError, AttributeError, ValueError) as exc:
        return {"passed": False, "baseline": {}, "current": {}, "regressions": [f"invalid_evidence:{exc}"]}
    if not b_values:
        regressions.append("empty_baseline_evidence")
    for key in sorted(b_values.keys() | c_values.keys()):
        old_name, old = b_values.get(key, ("", None))
        name, new = c_values.get(key, ("", None))
        pair = (old, new) if key in b_values else (new,)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pair):
            regressions.append(f"missing_or_nonfinite:{key}")
            continue
        if key in ("coded_bler", "residual_bler") and any(not 0 <= v <= 1 for v in pair):
            regressions.append(f"invalid_bler:{key}")
            continue
        if key not in b_values:
            continue
        if old_name != name:
            regressions.append(f"metric_identity_changed:{key}")
        elif key in ("coded_bler", "residual_bler"):
            if new - old > max_bler_increase:
                regressions.append(f"regression:bler_increase:{key}")
        elif key == "evm_pct":
            if min(old, new) < 0 or new - old > max_evm_increase_pct:
                regressions.append("regression:evm_increase_or_invalid")
        else:
            lower_is_better = "improvement" not in name and any(term in name for term in ("nmse", "rmse", "error", "outage", "crb"))
            degradation = new - old if lower_is_better else old - new
            if degradation > abs(old) * max_se_drop_pct / 100.0:
                regressions.append(f"regression:metric_drop:{key}({old}->{new})")
    def summary(values: dict[str, tuple[str, Any]]) -> dict[str, Any]:
        means = [value for key, (_, value) in values.items() if key == "composed" or key.startswith("block:")]
        return {"mean_metric": next(iter(means), None),
                "bler": values.get("residual_bler", values.get("coded_bler", ("", None)))[1],
                "evm_pct": values.get("evm_pct", ("", None))[1]}

    return {"passed": not regressions, "baseline": summary(b_values), "current": summary(c_values),
            "regressions": regressions}


__all__ = [
    "WCEVerificationDossier",
    "build_wce_dossier",
    "compare_wce_verdicts",
    "verify_wce_dossier_integrity",
]
