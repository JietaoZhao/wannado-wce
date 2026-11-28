import json
from unittest.mock import patch

import pytest

from wannado.wce import compose_wce_spec
from wannado.wce.cli import main
from wannado.wce.intake.archetypes import audit_wce_spec
from wannado.wce.intake.composer import update_wce_spec_with_diff
from wannado.wce.reporter.dossier import build_wce_dossier, verify_wce_dossier_integrity
from wannado.wce.reporter.env_reporter import WCEReport


@pytest.mark.parametrize("key,value", [("bandwidth_hz", float("nan")), ("slot_duration_ms", 0.),
                                       ("num_rx", 1.5), ("tx_power_dbm", float("inf"))])
def test_stage_zero_rejects_invalid_radio_parameters(key, value):
    spec, _ = compose_wce_spec("3.5 GHz UMa")
    setattr(spec, key, value)
    assert not audit_wce_spec(spec).ok


@pytest.mark.parametrize("updates", [{"carier_fc_ghz": 6.}, {"num_tx": 1.5}, {"bandwidth_hz": float("nan")}])
def test_invalid_diff_is_reported_before_it_can_be_saved(updates):
    spec, _ = compose_wce_spec("3.5 GHz UMa")
    with pytest.raises(ValueError):
        update_wce_spec_with_diff(spec, updates)


def test_latex_tables_escape_literal_text_once():
    spec, _ = compose_wce_spec("3.5 GHz UMa")
    spec.problem_name = r"beam_{A}\port&~^%"
    report = WCEReport(spec.problem_name, "IC", [0], "cpu", "fixture", "", spec)
    escaped = r"beam\_\{A\}\textbackslash{}port\&\~{}\^{}\%"
    assert escaped in report.to_params_latex()
    assert escaped in report.to_results_latex()


def test_strict_cli_always_executes_the_live_check(tmp_path):
    with patch("wannado.wce.cli.verify_jit_adapter_file", return_value={"ok":False}) as verify:
        rc = main(["jit-recipe","quadriga_lib","--require-live","--write-dir",str(tmp_path),"--json"])
    assert rc == 1
    verify.assert_called_once()


@pytest.mark.parametrize("which", ["bad_json", "payload_sha256", "hmac_sha256"])
def test_malformed_signed_evidence_returns_invalid(tmp_path, which):
    path = tmp_path/"report.json"
    rep = build_wce_dossier({"passed":True}, signing_key="fixture").to_dict()
    rep[which] = "损坏"
    path.write_text("{" if which == "bad_json" else json.dumps(rep))
    assert not verify_wce_dossier_integrity(path, signing_key="fixture")["valid"]


def test_generic_recipe_checks_import_even_if_distribution_is_present(tmp_path):
    import importlib.util

    from wannado.wce.standards.jit_recipes import write_jit_adapter_bundle

    path = write_jit_adapter_bundle("quadriga_lib", dest_dir=tmp_path)["adapter_py"]
    spec = importlib.util.spec_from_file_location("wce_generated_generic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with (patch.object(module, "check_tool_platform_readiness", return_value={"installed": True}),
          patch("importlib.import_module", side_effect=ImportError("native loader unavailable"))):
        check = module.run_self_test(require_live=True)
    assert not check["ok"] and check["verification_mode"] == "synthetic_contract_smoke"
