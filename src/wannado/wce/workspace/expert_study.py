"""Reproducible, CPU complex-baseband experiments on an expert's own channel."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from wannado.wce.audit.expert_channel import expert_seed, load_expert_factory, verify_expert_channel
from wannado.wce.audit.verify_gate import verify_wce_target
from wannado.wce.intake.spec import WCESpec
from wannado.wce.reporter.study_inputs import asset_digests, runtime_identity
from wannado.wce.rf.sigmf_compare import compare_sigmf_recordings


def _train_beam(path: Path, spec: WCESpec, seed: int, steps: int) -> dict[str, Any]:
    """Fit one unit-norm transmit vector against a fixed channel realization."""
    with load_expert_factory(path) as factory, expert_seed(seed):
        generator = torch.Generator().manual_seed(seed)
        initial = torch.randn(spec.num_tx, dtype=torch.complex64, generator=generator)
        initial = initial / initial.norm()
        beam = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.Adam([beam], lr=0.05)

        def receive_power() -> torch.Tensor:
            # Recreate internal buffers, fading and noise at every evaluation.
            with expert_seed(seed):
                model = factory(deepcopy(spec), seed).eval().requires_grad_(False)
                x = (beam / beam.norm()).repeat(4, 1)
                y = model(x)
                return y.abs().square().mean()

        start = float(receive_power().detach())
        if not math.isfinite(start) or start <= 0:
            raise ValueError("Fixed beam has zero or non-finite initial received power.")
        first_grad = 0.0
        for step in range(steps):
            optimizer.zero_grad()
            loss = -receive_power() / start
            loss.backward()
            if beam.grad is None or not torch.isfinite(beam.grad).all():
                raise ValueError("Beam gradient is absent or non-finite.")
            if step == 0:
                first_grad = float(beam.grad.norm())
            optimizer.step()
        final = float(receive_power().detach())
        displacement = float(((beam / beam.norm()).detach() - initial).norm())
        if not all(math.isfinite(v) for v in (first_grad, final, displacement)):
            raise ValueError("Non-finite beam experiment result.")
        return {"seed": seed, "passed": True, "initial_rx_power": start, "final_rx_power": final,
                "steps": steps, "first_grad_norm": first_grad, "beam_displacement": displacement}


def run_expert_study(spec: WCESpec, *, channel_path: str | Path | None = None,
                     seeds: Sequence[int] = (0, 1, 2), training_steps: int = 0,
                     assets: Mapping[str, str | Path] | None = None,
                     capture_pair: Sequence[str | Path] | None = None, expected_gain_db: float | None = None,
                     gain_tolerance_db: float = 0.25, max_peak_shift_hz: float | None = None) -> dict[str, Any]:
    """Keep the reference calibration and customer channel measurements separately attributable."""
    seeds = tuple(seeds)
    if (len(seeds) < 3 or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Provide at least three distinct integer seeds between 0 and 2^32-1.")
    if type(training_steps) is not int or training_steps < 0 or (training_steps and channel_path is None):
        raise ValueError("Beam training requires a channel and a nonnegative integer step count.")
    assets = dict(assets or {})
    asset_ids = asset_digests(assets)
    if capture_pair is None and (expected_gain_db is not None or max_peak_shift_hz is not None or gain_tolerance_db != 0.25):
        raise ValueError("Digital IQ acceptance thresholds require a capture pair.")
    capture = None
    if capture_pair is not None:
        if isinstance(capture_pair, (str, bytes)) or len(capture_pair) != 2:
            raise ValueError("Supply the reference and candidate SigMF recordings.")
        capture = compare_sigmf_recordings(capture_pair[0], capture_pair[1], carrier_hz=spec.carrier_fc_ghz * 1e9,
                                           expected_gain_db=expected_gain_db, gain_tolerance_db=gain_tolerance_db,
                                           max_peak_shift_hz=max_peak_shift_hz)
    path = Path(channel_path).resolve() if channel_path is not None else None
    source = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
    with expert_seed(seeds[0]):
        reference = verify_wce_target(wce_spec=spec, seeds=seeds, run_3gpp_calibration=True).to_dict()
    expert = verify_expert_channel(path, spec, seeds=seeds) if path is not None else None
    training = None
    if path is not None and training_steps and expert is not None and expert["passed"]:
        runs = []
        for seed in seeds:
            try:
                runs.append(_train_beam(path, spec, seed, training_steps))
            except Exception as exc:  # noqa: BLE001 -- preserve failures in customer code per seed
                runs.append({"seed": seed, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
        training = {"passed": all(r["passed"] for r in runs), "runs": runs}
    if path and (expert is None or expert["source_sha256"] != source or
                 hashlib.sha256(path.read_bytes()).hexdigest() != source):
        raise ValueError("Channel source changed during the experiment.")
    if asset_digests(assets) != asset_ids:
        raise ValueError("Declared input assets changed during the study.")
    protocol = {"seeds": list(seeds), "training_steps": training_steps, "device": "cpu",
                "dtype": "complex64", "beam_batch_size": 4, "optimizer": "Adam", "learning_rate": 0.05,
                "phy_snr_db": 12.0, "reference_calibration": True}
    return {"schema_version": "wannado.wce.study.v1", "passed": bool(reference["passed"] and
            (expert is None or expert["passed"]) and (training is None or training["passed"])
            and (capture is None or capture["passed"])),
            "protocol": protocol, "reference_gate": reference, "expert_channel": expert,
            "experiment": "Fixed-realization, unit-norm transmit beam. Mean received power in linear sample units.",
            "beam_training": training, "capture_comparison": capture,
            "inputs": {"channel_sha256": source, "assets": asset_ids, "runtime": runtime_identity()}}
