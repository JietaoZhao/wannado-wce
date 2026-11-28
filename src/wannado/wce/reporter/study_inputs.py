"""Identify the WCE implementation and declared companion files used in a study."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any


def digest_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def asset_digests(assets: Mapping[str, str | Path]) -> dict[str, str]:
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) for name in assets):
        raise ValueError("Give each asset a stable alphanumeric name (dots, dashes and underscores allowed).")
    return {name: digest_file(path) for name, path in sorted(assets.items())}


def runtime_identity() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    files = sorted([*root.rglob("*.py"), root / "catalog" / "registry.json"])
    inventory = [[p.relative_to(root).as_posix(), digest_file(p)] for p in files]
    identity = json.dumps(inventory, ensure_ascii=True, separators=(",", ":")).encode()
    return {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            "packages": {pkg: version(pkg) for pkg in ("numpy", "torch", "scipy", "PyYAML", "matplotlib")},
            "wce_source_sha256": hashlib.sha256(identity).hexdigest()}
