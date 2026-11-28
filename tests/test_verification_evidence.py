import json

import pytest

from wannado.wce.agent_kit import _upsert_marked_block
from wannado.wce.audit.rigor_auditor import audit_wce_rigor
from wannado.wce.core.types import ProvisionResult
from wannado.wce.reporter.dossier import build_wce_dossier, compare_wce_verdicts
from wannado.wce.standards.jit_recipes import verify_jit_adapter_file


def runs():
    return [ProvisionResult("awgn_link", i, 0., {}, metrics={"shannon_capacity_mbps": 10. + i})
            for i in range(3)]


@pytest.mark.parametrize("bad", ["missing", "nan", "duplicate", "doppler", "distance"])
def test_rigor_requires_each_seed_to_supply_valid_evidence(bad):
    items = runs()
    if bad == "missing":
        items[-1].metrics.clear()
    elif bad == "nan":
        items[-1].metrics["shannon_capacity_mbps"] = float("nan")
    elif bad == "duplicate":
        items[-1].seed = items[0].seed
    elif bad == "doppler":
        items[-1].diagnostics["lag1_autocorr_gap"] = float("nan")
    else:
        items[-1].diagnostics.update(min_tx_rx_distance_m=float("nan"), rayleigh_distance_m=5., assumed_farfield=True)
    assert not audit_wce_rigor(items).passed


def result(value):
    return {"composed_rigor": {"primary_metric_name": "mean_spectral_efficiency_bps_hz",
                               "seed_stats": {"mean": value}}}


@pytest.mark.parametrize("baseline,current", [
    ({}, {}), (result(3), {}), (result(float("inf")), result(3)), (result(3), result(float("nan"))),
    (result(0), result(-1)), ({"phy_validation": {"coded_bler": .1, "evm_pct": 1.}}, {"phy_validation": {"evm_pct": 1.}}),
])
def test_baseline_rejects_absent_or_unusable_metrics(baseline, current):
    assert not compare_wce_verdicts(baseline, current)["passed"]


def test_later_block_regressions_are_compared_by_identity():
    base = {"rigor_reports": {"one": {"seed_stats": {"mean": 7.}}, "two": {"seed_stats": {"mean": 9.}}}}
    cur = {"rigor_reports": {"one": {"seed_stats": {"mean": 7.}}, "two": {"seed_stats": {"mean": 1.}}}}
    assert not compare_wce_verdicts(base, cur)["passed"]


def test_dossier_requires_a_boolean_verdict():
    with pytest.raises(TypeError):
        build_wce_dossier({"passed": "false"}, signing_key="fixture")


@pytest.mark.parametrize("markers", ["<!-- wannado-wce:start -->", "<!-- wannado-wce:end -->",
                                     "<!-- wannado-wce:start -->\n<!-- wannado-wce:start -->\n<!-- wannado-wce:end -->"])
def test_malformed_markers_preserve_user_text(tmp_path, markers):
    path = tmp_path/"AGENTS.md"
    before = f"local instructions\n{markers}\nresearch notes\n"
    path.write_text(before)
    with pytest.raises(ValueError):
        _upsert_marked_block(path, "replacement")
    assert path.read_text() == before


def test_live_gate_rejects_successful_synthetic_adapter(tmp_path):
    path = tmp_path/"adapter.py"
    report = {"ok": True, "verification_mode": "synthetic_contract_smoke", "live_library_installed": False}
    path.write_text(f"print({json.dumps(report)!r})")
    assert verify_jit_adapter_file(path)["ok"]
    assert not verify_jit_adapter_file(path, require_live=True)["ok"]
