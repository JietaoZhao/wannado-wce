import json

import pytest
import torch

from wannado.wce.cli import main
from wannado.wce.reporter.study_inputs import asset_digests, digest_file
from wannado.wce.rf.sigmf_io import write_sigmf_recording


def test_signed_recording_study_and_recipient_inputs(tmp_path, monkeypatch, capsys):
    n = torch.arange(32)
    iq = torch.exp(2j * torch.pi * n / 8)
    args = {"sample_rate_hz": 1920000, "center_freq_hz": 3.5e9}
    reference, _ = write_sigmf_recording(iq, tmp_path / "ref", **args)
    candidate, _ = write_sigmf_recording(iq / 2, tmp_path / "rx", **args)
    asset = tmp_path / "fixture.config"
    asset.write_text("controlled gain")
    monkeypatch.setenv("WCE_UNIT_KEY", "unit")
    directory = tmp_path / "study"
    common = ["--capture-pair", str(reference), str(candidate), "--expected-gain-db", "-6.02",
              "--asset", f"config={asset}", "--signing-key-env", "WCE_UNIT_KEY"]
    assert main(["study", "--example", "--train-steps", "2", "--out", str(directory), *common]) == 0
    capsys.readouterr()
    verify = ["study-verify", str(directory), "--signing-key-env", "WCE_UNIT_KEY", "--asset", f"config={asset}"]
    assert main(verify) == 0
    evidence = json.loads(capsys.readouterr().out)
    assert evidence["authenticated"] and evidence["inputs"]["assets"] == {"config": digest_file(asset)}
    asset.write_text("different gain")
    assert main(verify) == 1
    assert "asset inventory" in json.loads(capsys.readouterr().out)["errors"][0]

    assert main(["capture-check", str(reference), str(candidate), "--carrier-hz", "99500000"]) == 1
    assert json.loads(capsys.readouterr().out)["metrics"] == {}
    with pytest.raises(ValueError, match="stable"):
        asset_digests({"nested/name": asset})
    assert main(["study", "--out", str(tmp_path / "new"), "--expected-gain-db", "0"]) == 2


@pytest.mark.parametrize("override", [{"num_txx": 6}, {"num_tx": 3.4}, {"carrier_fc_ghz": True}])
def test_study_refuses_ambiguous_manual_parameters(tmp_path, override, capsys):
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"problem_name": "manual", **override}))
    assert main(["study", "--spec", str(path), "--out", str(tmp_path / "receipt")]) == 2
    assert next(iter(override)) in capsys.readouterr().err
    assert not (tmp_path / "receipt").exists()
