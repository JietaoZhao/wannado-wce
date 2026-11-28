import json

import pytest

from wannado.wce.agent_kit import install_agent_kit
from wannado.wce.core.types import ProvisionResult
from wannado.wce.reporter.env_reporter import _write_fallback_svg, evaluate_wce_suite


@pytest.mark.parametrize("audit", [True, False])
@pytest.mark.parametrize("second", [{}, {"snr": float("nan")}, {"snr": float("inf")}])
def test_incomplete_primary_metric_survives_as_unavailable(tmp_path, audit, second):
    def provision_fixture(seed):
        return ProvisionResult("fixture", seed, .01, {}, metrics={"snr": 10.} if seed == 0 else second)

    report = evaluate_wce_suite([provision_fixture], seeds=(0, 1), run_audit=audit, run_preflight=False)
    summary = report.block_summaries[0]
    assert summary.seed_stats == {}
    assert "N/A" in report.to_results_latex()
    assert "N/A" in report.format_environment_provenance_md()
    doc = json.loads(report.to_json(), parse_constant=lambda s: pytest.fail(f"invalid JSON {s}"))
    assert doc["blocks"][0]["seed_runs"][0]["metrics"]["snr"] == 10
    assert doc["blocks"][0]["seed_runs"][1]["metrics"].get("snr") is None
    figure = _write_fallback_svg(report, tmp_path / "chart.svg").read_text()
    assert 'fill="#2563eb"' not in figure


def test_physical_zero_remains_a_valid_measurement():
    def provision_zero(seed):
        return ProvisionResult("zero", seed, .01, {}, metrics={"snr": 0.})

    report = evaluate_wce_suite([provision_zero], seeds=(1, 2), run_audit=False, run_preflight=False)
    assert report.block_summaries[0].seed_stats["mean"] == 0.


@pytest.mark.parametrize(("ide", "name"), [("codex", "AGENTS.md"), ("claude", "CLAUDE.md")])
@pytest.mark.parametrize("has_markers", [True, False])
def test_install_preserves_crlf_bytes_outside_own_markers(tmp_path, ide, name, has_markers):
    prefix = b"\xef\xbb\xbf# Local\r\n\r\n<!-- other:start -->\r\nUser bytes\r\n<!-- other:end -->\r\n"
    suffix = b"\r\n\r\nUser suffix\nwith mixed endings\r\n"
    start, end = b"<!-- wannado-wce:start -->", b"<!-- wannado-wce:end -->"
    other = prefix + (start + b"\r\nstale\r\n" + end if has_markers else b"") + suffix
    path = tmp_path / name
    path.write_bytes(other)
    install_agent_kit(tmp_path, ide=ide)
    installed = path.read_bytes()
    if has_markers:
        assert installed.split(start)[0] == prefix
        assert installed.split(end)[1] == suffix
    else:
        assert installed.startswith(other)
    assert start + b"\r\n" in installed
    install_agent_kit(tmp_path, ide=ide)
    assert path.read_bytes() == installed
