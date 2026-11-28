from dataclasses import replace

import pytest

from wannado.wce import compose_wce_spec, verify_wce_target
from wannado.wce.audit import verify_gate
from wannado.wce.reporter.dossier import build_wce_dossier, compare_wce_verdicts


def test_declared_baselines_must_be_executed_and_recorded():
    spec, _ = compose_wce_spec("UMa 3.5 GHz multi-user scheduling")
    spec.baseline_blocks = ["awgn_link", "missing_baseline"]
    report = verify_wce_target(wce_spec=spec, with_phy_check=False)
    assert not report.passed and "unknown_baseline:missing_baseline" in report.red_flags
    assert report.rigor_reports["awgn_link"]["passed"]


def test_requested_harq_has_an_explicit_outcome():
    report = verify_wce_target(blocks=["proportional_fair"], with_phy_check=False, run_harq_amc=True)
    assert not report.passed and report.checks["harq_amc_ok"] is False


def test_nonfinite_evm_fails_even_when_bit_error_rates_are_valid(monkeypatch):
    evaluate = verify_gate.evaluate_link_level_phy

    def bad_evm(*args, **kwargs):
        return replace(evaluate(*args, **kwargs), evm_pct=float("nan"))

    monkeypatch.setattr(verify_gate, "evaluate_link_level_phy", bad_evm)
    report = verify_wce_target(query="UMa 3.5 GHz")
    assert not report.checks["link_level_phy_ok"]


@pytest.mark.parametrize("fields", [{"checks": {"stage3": False}}, {"checks": {"stage3": "false"}},
                                    {"red_flags": ["missing_classic_baseline_reference"]}])
def test_cannot_seal_an_internally_contradictory_pass(fields):
    with pytest.raises((TypeError, ValueError)):
        build_wce_dossier({"passed": True, **fields}, signing_key="fixture")


def test_ckm_improvement_drop_is_a_regression():
    def payload(value):
        return {"rigor_reports": {"ckm": {"primary_metric_name": "ckm_rmse_improvement_db",
                                          "seed_stats": {"mean": value}}}}

    assert not compare_wce_verdicts(payload(5.), payload(1.))["passed"]
    assert compare_wce_verdicts(payload(1.), payload(5.))["passed"]


def test_archived_baseline_metrics_are_authenticated_and_comparable():
    from wannado.wce.reporter.dossier import verify_wce_dossier_integrity

    report = verify_wce_target(blocks=["awgn_link"], with_phy_check=False)
    raw = build_wce_dossier(report, signing_key="fixture").to_dict()
    assert raw["rigor_reports"] == report.rigor_reports
    assert compare_wce_verdicts(raw, report)["passed"]
    raw["rigor_reports"]["awgn_link"]["seed_stats"]["mean"] += 1
    assert not verify_wce_dossier_integrity(raw, signing_key="fixture")["valid"]


def test_declaring_traffic_as_comparator_does_not_count_as_a_classical_control():
    from wannado.wce import evaluate_wce_suite

    report = evaluate_wce_suite(["traffic_ftp_models"], baseline_blocks=["traffic_ftp_models"],
                                seeds=(0, 1, 2), run_preflight=False)
    assert "missing_classic_baseline_reference" in report.block_summaries[0].audit.red_flags
