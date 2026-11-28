"""Directional derivative and repeatability checks on a trusted expert's complex baseband channel."""

from __future__ import annotations

import hashlib
import math
import random
import runpy
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
import torch
from torch import nn

from wannado.wce.intake.spec import WCESpec

_factory_lock = RLock()


@contextmanager
def expert_seed(seed: int) -> Iterator[None]:
    """Replay the CPU torch, Python and NumPy legacy RNG streams; restore them on exit."""
    with _factory_lock, torch.random.fork_rng(devices=[]):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


@contextmanager
def load_expert_factory(interface_path: str | Path) -> Iterator[Callable[[WCESpec, int], nn.Module]]:
    """Import a trusted local script, allowing its factory to import sibling code lazily."""
    path = Path(interface_path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a Python interface file.")
    with _factory_lock:
        original_names = set(sys.modules)
        directory = str(path.parent)
        sys.path.insert(0, directory)
        try:
            factory = runpy.run_path(str(path)).get("build_channel")
            if not callable(factory):
                raise TypeError("Define build_channel(spec, seed) returning a torch.nn.Module in the interface.")
            yield factory
        finally:
            sys.path.remove(directory)
            for name in set(sys.modules) - original_names:
                source = getattr(sys.modules.get(name), "__file__", None)
                if source:
                    origin = Path(source).resolve()
                    top = path.parent / name.split(".", 1)[0]
                    # An embedded venv is below the project directory too. Only
                    # unload modules resolved from the project import root.
                    if origin == top.with_suffix(".py") or origin.is_relative_to(top):
                        sys.modules.pop(name, None)


def _make(factory: Callable, spec: WCESpec, seed: int) -> nn.Module:
    with expert_seed(seed):
        module = factory(deepcopy(spec), seed)
    if not isinstance(module, nn.Module):
        raise TypeError("build_channel(spec, seed) must return a torch.nn.Module.")
    return module.eval()


def _forward(module: nn.Module, x: torch.Tensor, nr: int, seed: int) -> torch.Tensor:
    with expert_seed(seed):
        y = module(x)
    if not isinstance(y, torch.Tensor) or y.device.type != "cpu" or y.shape != (x.shape[0], nr) or not y.is_complex():
        raise ValueError(f"Expected a complex CPU output with shape ({x.shape[0]}, {nr}).")
    if not torch.isfinite(y).all():
        raise ValueError("The channel returned nonfinite samples.")
    return y


def _probe(
    factory: Callable,
    spec: WCESpec,
    seed: int,
    batch: int,
    step: float,
    rtol: float,
    atol: float,
    metrics: dict[str, Any],
    errors: list[str],
) -> None:
    module = _make(factory, spec, seed)
    gen = torch.Generator().manual_seed(seed ^ 0x57CE)
    x = torch.randn(batch, spec.num_tx, dtype=torch.complex64, generator=gen, requires_grad=True)
    y = _forward(module, x, spec.num_rx, seed)
    repeat = _forward(_make(factory, spec, seed), x.detach(), spec.num_rx, seed)
    if not torch.equal(y.detach(), repeat.detach()):
        errors.append("Channel output differs after rebuilding with the same seed and input.")
    in_power = x.detach().to(torch.complex128).abs().square().mean().item()
    out_power = y.detach().to(torch.complex128).abs().square().mean().item()
    if not math.isfinite(out_power) or not math.isfinite(out_power / in_power):
        errors.append("The channel produced nonfinite received power or gain.")
        return
    metrics.update(input_power=in_power, output_power=out_power, power_gain=out_power / in_power)
    if out_power == 0:
        errors.append("Zero received power at the probe; the connected gradient has not been demonstrated.")
        return
    # One real scalar receive projection retains phase sensitivity. Measure in units
    # of received RMS so path loss does not trivially satisfy the absolute tolerance.
    receiver = torch.randn(y.shape, dtype=torch.complex64, generator=gen).to(torch.complex128)

    def objective(output: torch.Tensor) -> torch.Tensor:
        return (receiver.conj() * output.to(torch.complex128)).real.sum() / math.sqrt(output.numel())

    params = {name: p for name, p in module.named_parameters() if p.requires_grad}
    loss = objective(y)
    if not loss.requires_grad:
        errors.append("The output is disconnected from autograd.")
        return
    grads = torch.autograd.grad(loss, [x, *params.values()], allow_unused=True)
    scale = math.sqrt(out_power)
    comparisons: list[dict[str, Any]] = []
    metrics["directional_checks"] = comparisons

    def compare(
        label: str, gradient: torch.Tensor, direction: torch.Tensor, plus: torch.Tensor, minus: torch.Tensor
    ) -> None:
        grad = gradient.detach().to(torch.complex128)
        predicted = (grad.conj() * direction.to(torch.complex128)).real.sum().item() / scale
        numerical = ((objective(plus) - objective(minus)) / (2 * step)).item() / scale
        error = abs(numerical - predicted)
        passed = math.isfinite(error) and error <= atol + rtol * max(abs(numerical), abs(predicted))
        comparisons.append(
            {
                "direction": label,
                "autograd": predicted if math.isfinite(predicted) else None,
                "finite_difference": numerical if math.isfinite(numerical) else None,
                "abs_error": error if math.isfinite(error) else None,
                "passed": passed,
            }
        )
        if not passed:
            errors.append(f"Directional derivative mismatch for {label}.")

    x_grad = grads[0]
    if x_grad is None or not torch.isfinite(x_grad).all() or not x_grad.abs().any():
        errors.append("The transmit input has a missing, zero or nonfinite gradient.")
    else:
        metrics["input_grad_norm"] = float(x_grad.to(torch.complex128).norm().item())
        real_direction = torch.randn(x.shape, generator=gen)
        with torch.no_grad():
            for label, direction in (("input.real", real_direction), ("input.imag", 1j * real_direction)):
                plus = _forward(module, x + step * direction, spec.num_rx, seed)
                minus = _forward(module, x - step * direction, spec.num_rx, seed)
                compare(label, x_grad, direction, plus, minus)

    trainable: dict[str, Any] = {}
    metrics["trainable_parameters"] = trainable
    for (name, param), grad in zip(params.items(), grads[1:], strict=True):
        if grad is None or not torch.isfinite(grad).all():
            errors.append(f"Trainable parameter {name} is disconnected or has a nonfinite gradient.")
            trainable[name] = {"grad_norm": None}
            continue
        trainable[name] = {"grad_norm": float(grad.to(torch.complex128).norm().item())}
        original = param.detach().clone()
        real_d = torch.randn(param.shape, dtype=param.real.dtype, generator=gen)
        directions = [("real", real_d)]
        if param.is_complex():
            directions.append(("imag", 1j * real_d))
        with torch.no_grad():
            try:
                for component, direction in directions:
                    param.copy_(original + step * direction)
                    plus = _forward(module, x, spec.num_rx, seed).clone()
                    param.copy_(original - step * direction)
                    minus = _forward(module, x, spec.num_rx, seed)
                    compare(f"parameter.{name}.{component}", grad, direction, plus, minus)
            finally:
                param.copy_(original)


def verify_expert_channel(
    interface_path: str | Path,
    spec: WCESpec,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    batch_size: int = 4,
    fd_step: float = 0.01,
    rtol: float = 0.02,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Check a fixed-realization port map with centered real/imaginary perturbations.

    Input is complex64 [batch, num_tx], output is complex [batch, num_rx]. Power
    gains are reported at the actual scale; this check imposes no unit-power model.
    Evidence covers the sampled directions and seeds on CPU in evaluation mode.
    """
    ids = list(seeds)
    if len(ids) < 3 or any(type(s) is not int or not 0 <= s < 2**63 for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("Provide at least three distinct nonnegative 63-bit integer seeds.")
    if type(batch_size) is not int or batch_size < 1 or min(spec.num_tx, spec.num_rx) < 1:
        raise ValueError("Batch size and port counts must be positive.")
    if not all(math.isfinite(v) and v >= 0 for v in (fd_step, rtol, atol)) or fd_step == 0:
        raise ValueError("Finite differences need a positive step and finite nonnegative tolerances.")
    path = Path(interface_path).resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows: list[dict[str, Any]] = []
    with expert_seed(0), load_expert_factory(path) as factory:
        for seed in ids:
            metrics: dict[str, Any] = {}
            errors: list[str] = []
            try:
                _probe(factory, spec, seed, batch_size, fd_step, rtol, atol, metrics, errors)
            except Exception as exc:  # noqa: BLE001 -- record exceptions from trusted expert code per seed
                # A failing user module is evidence for this seed. Other seeds still run.
                errors.append(f"{type(exc).__name__}: {exc}")
            rows.append({"seed": seed, "passed": not errors, "metrics": metrics, "errors": errors})
    return {
        "schema_version": "wce.expert_channel.v1",
        "passed": all(row["passed"] for row in rows),
        "source_sha256": digest,
        "protocol": {
            "device": "cpu",
            "dtype": "complex64",
            "seeds": ids,
            "batch_size": batch_size,
            "num_tx": spec.num_tx,
            "num_rx": spec.num_rx,
            "fd_step": fd_step,
            "rtol": rtol,
            "atol": atol,
            "derivative_units": "per_received_rms",
        },
        "runs": rows,
    }
