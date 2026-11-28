import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from wannado.wce.audit.expert_channel import verify_expert_channel
from wannado.wce.intake.spec import WCESpec


@pytest.fixture
def spec():
    return WCESpec("probe", "custom", "IC", "link gain", num_tx=3, num_rx=2)


def write_factory(directory: Path, body: str, *, setup: str = "", custom: str = "") -> Path:
    path = directory / "interface.py"
    path.write_text(
        "import torch\nfrom torch import nn\n" + custom + "\n"
        "class Channel(nn.Module):\n"
        "    def __init__(self, spec, seed):\n"
        "        super().__init__()\n        self.seed = seed\n"
        "        self.weight = nn.Parameter(0.01 * torch.randn(spec.num_rx, spec.num_tx, dtype=torch.complex64))\n"
        + setup
        + "\n    def forward(self, x):\n        "
        + body
        + "\n"
        "def build_channel(spec, seed):\n    return Channel(spec, seed)\n",
        encoding="utf-8",
    )
    return path


def test_complex_mimo_gain_and_gradients(tmp_path, spec):
    (tmp_path / "wce_local_probe_gain.py").write_text("gain = 0.125\n")
    path = write_factory(tmp_path, "from wce_local_probe_gain import gain\n        return gain * (x @ self.weight.T)")
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    result = verify_expert_channel(path, spec)
    assert result["passed"], result
    assert result["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result == verify_expert_channel(path, spec)
    assert "wce_local_probe_gain" not in sys.modules
    assert random.getstate() == random_state
    for after, before in zip(np.random.get_state(), numpy_state, strict=True):
        np.testing.assert_equal(after, before)
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert [row["seed"] for row in result["runs"]] == [0, 1, 2]
    for row in result["runs"]:
        metrics = row["metrics"]
        assert 0 < metrics["power_gain"] < 1e-4
        assert metrics["output_power"] / metrics["input_power"] == pytest.approx(metrics["power_gain"])
        assert metrics["input_grad_norm"] > 0
        assert metrics["trainable_parameters"]["weight"]["grad_norm"] > 0
        assert [c["direction"] for c in metrics["directional_checks"]] == [
            "input.real",
            "input.imag",
            "parameter.weight.real",
            "parameter.weight.imag",
        ]
    json.dumps(result, allow_nan=False)


def test_nonzero_but_wrong_imaginary_gradient_fails(tmp_path, spec):
    path = write_factory(
        tmp_path,
        "return Wrong.apply(x) @ self.weight.T",
        custom="""
class Wrong(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, dy):
        return dy.conj()
""",
    )
    result = verify_expert_channel(path, spec)
    assert not result["passed"]
    for row in result["runs"]:
        assert row["errors"] == ["Directional derivative mismatch for input.imag."]
        assert row["metrics"]["input_grad_norm"] > 0


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("return x", "shape"),
        ("return (x @ self.weight.T).real", "complex"),
        ("return (x @ self.weight.T) * float('nan')", "nonfinite"),
        ("return (x @ self.weight.T) * 0", "Zero received power"),
        ("return x.detach() @ self.weight.T", "transmit input"),
        ("return x @ self.weight.detach().T", "Trainable parameter weight"),
        ("return (x @ self.weight.T).detach()", "disconnected"),
    ],
)
def test_failed_channel_retains_each_reason(tmp_path, spec, body, message):
    result = verify_expert_channel(write_factory(tmp_path, body), spec)
    assert not result["passed"]
    assert len(result["runs"]) == 3
    assert all(any(message in e for e in row["errors"]) for row in result["runs"])
    json.dumps(result, allow_nan=False)


def test_only_failed_realization_is_held(tmp_path, spec):
    path = write_factory(tmp_path, "return x if self.seed == 11 else x @ self.weight.T")
    result = verify_expert_channel(path, spec, seeds=(7, 11, 15))
    assert not result["passed"]
    assert [(r["seed"], r["passed"]) for r in result["runs"]] == [(7, True), (11, False), (15, True)]


@pytest.mark.parametrize("options", [{"seeds": [0, 1, 1]}, {"seeds": [0, 1]}, {"rtol": float("nan")}, {"fd_step": 0}])
def test_invalid_protocol_rejected(tmp_path, spec, options):
    with pytest.raises(ValueError):
        verify_expert_channel(write_factory(tmp_path, "return x"), spec, **options)

def test_factory_preserves_packages_from_embedded_virtualenv(tmp_path, monkeypatch):
    import sys

    from wannado.wce.audit.expert_channel import load_expert_factory

    third_party = tmp_path / ".venv" / "lib" / "site-packages"
    third_party.mkdir(parents=True)
    (third_party / "wce_embedded_wheel_fixture.py").write_text("identity = object()")
    monkeypatch.syspath_prepend(str(third_party))
    source = tmp_path / "channel.py"
    source.write_text("import wce_embedded_wheel_fixture\ndef build_channel(spec, seed): pass\n")
    try:
        with load_expert_factory(source):
            installed = sys.modules["wce_embedded_wheel_fixture"]
        assert sys.modules["wce_embedded_wheel_fixture"] is installed
    finally:
        sys.modules.pop("wce_embedded_wheel_fixture", None)
