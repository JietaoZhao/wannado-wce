"""CLI for an offline, independently reviewable wireless experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from wannado.wce.intake import WCESpec, compose_wce_spec
from wannado.wce.reporter.study_inputs import asset_digests, digest_file


def _gain_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expected-gain-db", type=float, help="Expected change in digital IQ power, in dB.")
    parser.add_argument("--gain-tolerance-db", type=float, default=0.25)
    parser.add_argument("--max-peak-shift-hz", type=float, help="Maximum absolute dominant-bin shift, in Hz.")


def _assets_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH",
                        help="Declared companion file, e.g. weights=weights.pt; repeat for each controlled input.")


def add_study_commands(sub: argparse._SubParsersAction) -> None:
    study = sub.add_parser("study", help="Audit a trusted PyTorch channel and export a portable study packet.")
    target = study.add_mutually_exclusive_group()
    target.add_argument("--query", help="Compose the WCE reference configuration from this research question.")
    target.add_argument("--spec", type=Path, help="Load the expert's saved WCESpec JSON or YAML.")
    assets = study.add_mutually_exclusive_group()
    assets.add_argument("--channel", type=Path, help="Trusted Python file defining build_channel(spec, seed).")
    assets.add_argument("--example", action="store_true", help="Exercise the packaged synthetic MIMO channel.")
    study.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    study.add_argument("--train-steps", type=int, default=0, help="Adam steps on a unit-norm transmit beam.")
    study.add_argument("--out", type=Path, required=True, help="A new directory for the complete packet.")
    study.add_argument("--capture-pair", nargs=2, type=Path, metavar=("REFERENCE", "CANDIDATE"),
                       help="Compare two common-scale SigMF recordings at the spec's carrier frequency.")
    _gain_arguments(study)
    _assets_argument(study)

    verify = sub.add_parser("study-verify", help="Check every delivered file and optional local source identities.")
    verify.add_argument("packet", type=Path)
    verify.add_argument("--channel", type=Path, help="Check separately delivered channel source against the receipt.")
    _assets_argument(verify)
    compare = sub.add_parser("study-compare", help="Compute matched baseline/candidate metrics from two packets.")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    for parser in (study, verify, compare):
        parser.add_argument("--signing-key-env", help="Read a shared HMAC secret from this environment variable.")
    capture = sub.add_parser("capture-check", help="Measure a pair of SigMF recordings independently of a WCESpec.")
    capture.add_argument("reference", type=Path)
    capture.add_argument("candidate", type=Path)
    capture.add_argument("--carrier-hz", type=float, required=True)
    _gain_arguments(capture)


def signing_key(name: str | None) -> str | None:
    if name is None:
        return None
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Signing key environment variable {name!r} is empty or missing.")
    return value


def _asset_paths(items: list[str]) -> dict[str, Path]:
    paths = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not path or name in paths:
            raise ValueError("Each --asset must be a unique NAME=PATH.")
        paths[name] = Path(path)
    return paths


def _check_supplied_inputs(result: dict[str, Any], args: argparse.Namespace) -> None:
    if not result["passed"] or not (args.channel or args.asset):
        return
    # Use the verifier's authenticated snapshot, never re-open study.json after verification.
    inputs = result["inputs"]
    if args.channel and digest_file(args.channel) != inputs.get("channel_sha256"):
        result["errors"].append("Supplied channel source differs from the recorded channel.")
    if args.asset and asset_digests(_asset_paths(args.asset)) != inputs.get("assets"):
        result["errors"].append("Supplied asset inventory differs from the recorded files.")
    result["passed"] = not result["errors"]


def run_study_command(args: argparse.Namespace) -> int:
    from wannado.wce.reporter.study_packet import compare_study_packets, verify_study_packet, write_study_packet
    from wannado.wce.rf.sigmf_compare import compare_sigmf_recordings
    from wannado.wce.workspace import example_channel
    from wannado.wce.workspace.expert_study import run_expert_study

    try:
        if args.command == "capture-check":
            result = compare_sigmf_recordings(args.reference, args.candidate, carrier_hz=args.carrier_hz,
                                              expected_gain_db=args.expected_gain_db, gain_tolerance_db=args.gain_tolerance_db,
                                              max_peak_shift_hz=args.max_peak_shift_hz)
        else:
            key = signing_key(args.signing_key_env)
            if args.command == "study-verify":
                result = verify_study_packet(args.packet, signing_key=key)
                _check_supplied_inputs(result, args)
            elif args.command == "study-compare":
                result = compare_study_packets(args.baseline, args.candidate, signing_key=key)
            else:
                if args.out.exists():
                    raise ValueError(f"Output already exists: {args.out}")
                spec = WCESpec.load(args.spec, strict=True) if args.spec else compose_wce_spec(
                    args.query or "UMa 3.5 GHz multi-user scheduling")[0]
                channel = Path(example_channel.__file__) if args.example else args.channel
                pair = tuple(args.capture_pair) if args.capture_pair else None
                evidence = run_expert_study(spec, channel_path=channel, seeds=args.seeds, training_steps=args.train_steps,
                                            assets=_asset_paths(args.asset), capture_pair=pair,
                                            expected_gain_db=args.expected_gain_db, gain_tolerance_db=args.gain_tolerance_db,
                                            max_peak_shift_hz=args.max_peak_shift_hz)
                files = write_study_packet(evidence, spec, args.out, signing_key=key)
                result = {"passed": evidence["passed"], "files": {k: str(p) for k, p in files.items()}}
        print(json.dumps(result, allow_nan=False))
        return 0 if result["passed"] else 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2
