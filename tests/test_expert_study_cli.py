import json
from pathlib import Path

import pytest

from wannado.wce.cli import main
from wannado.wce.intake import compose_wce_spec
from wannado.wce.workspace.expert_study import run_expert_study


def test_signed_example_and_beam_optimization(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WCE_TEST_KEY", "fixture")
    dest = tmp_path / "study"
    args = ["study", "--example", "--seeds", "7", "11", "23", "--train-steps", "5",
            "--out", str(dest), "--signing-key-env", "WCE_TEST_KEY"]
    assert main(args) == 0
    study = json.loads((dest / "study.json").read_text())
    assert study["reference_gate"]["calibration_report"]["passed"] and study["expert_channel"]["passed"]
    assert len(study["inputs"]["channel_sha256"]) == 64
    for row in study["beam_training"]["runs"]:
        assert row["steps"] == 5 and row["beam_displacement"] > 0
        assert row["first_grad_norm"] > 0 and row["final_rx_power"] > row["initial_rx_power"]
    assert main(args) == 2
    assert main(["study", "--out", str(tmp_path / "missing"), "--signing-key-env", "NONEXISTENT_WCE_KEY"]) == 2


def test_failed_expert_retains_reference_and_per_seed_causes(tmp_path):
    model = tmp_path / "broken.py"
    model.write_text("import torch\nclass C(torch.nn.Module):\n"
                     "    def forward(self, x): return x[:, :2].detach()\n"
                     "def build_channel(spec, seed): return C()\n")
    dest = tmp_path / "hold"
    assert main(["study", "--channel", str(model), "--train-steps", "3", "--out", str(dest)]) == 1
    study = json.loads((dest / "study.json").read_text())
    assert study["reference_gate"]["passed"] and study["beam_training"] is None
    assert all(r["errors"] for r in study["expert_channel"]["runs"])


def test_invalid_study_protocol():
    spec, _ = compose_wce_spec("UMa 3.5 GHz multi-user scheduling")
    with pytest.raises(ValueError, match="distinct"):
        run_expert_study(spec, seeds=(3, 3, 7))
    with pytest.raises(ValueError, match="training"):
        run_expert_study(spec, training_steps=1)
