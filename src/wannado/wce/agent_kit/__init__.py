"""Universal AI IDE skills & agent rule installers (AGENTS.md / Agent Skills standard + IDE adapters)."""

from __future__ import annotations

from pathlib import Path

AGENT_KIT_DIR = Path(__file__).resolve().parent
SKILL_PATH = AGENT_KIT_DIR / "SKILL.md"
TEMPLATES_DIR = AGENT_KIT_DIR / "templates"

_START_MARKER = "<!-- wannado-wce:start -->"
_END_MARKER = "<!-- wannado-wce:end -->"


def load_skill_text() -> str:
    """Return the canonical wannado-wce AI co-pilot SKILL.md contents."""
    return SKILL_PATH.read_text(encoding="utf-8")


def _upsert_marked_block(target_file: Path, section_body: str) -> Path:
    """Insert or cleanly update a marked wannado-wce instruction block without overwriting user or sibling blocks."""
    existing = target_file.read_bytes() if target_file.exists() else b""
    start, end = _START_MARKER.encode(), _END_MARKER.encode()
    starts, ends = existing.count(start), existing.count(end)
    # Read bytes to preserve BOMs, mixed line endings and all user-owned text.
    if starts or ends:
        if starts != 1 or ends != 1 or existing.index(end) < existing.index(start):
            raise ValueError(f"Ambiguous wannado-wce markers in {target_file}.")
        begin = existing.index(start)
        finish = existing.index(end) + len(end)
        original_block = existing[begin:finish]
    else:
        original_block = existing
    first_lf = original_block.find(b"\n")
    newline = b"\r\n" if first_lf > 0 and original_block[first_lf - 1:first_lf] == b"\r" else b"\n"
    body = section_body.strip().replace("\r\n", "\n").encode("utf-8").replace(b"\n", newline)
    block = newline.join((start, body, end))
    if starts:
        updated = existing[:begin] + block + existing[finish:]
    else:
        blank_line = existing.endswith((b"\n\n", b"\r\n\r\n"))
        sep = b"" if not existing or blank_line else newline if existing.endswith(b"\n") else newline * 2
        updated = existing + sep + block + newline
    if updated != existing:
        target_file.write_bytes(updated)
    return target_file


def install_agent_kit(
    project_dir: str | Path = ".",
    *,
    ide: str = "all",
) -> dict[str, Path]:
    """Install portable AI co-pilot skills and rules into a downstream project directory."""
    valid_ides = ("all", "universal", "cursor", "antigravity", "claude", "codex")
    if ide not in valid_ides:
        raise ValueError(f"Unsupported ide '{ide}'. Expected one of {valid_ides}.")

    root = Path(project_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    skill_text = load_skill_text()
    written: dict[str, Path] = {}

    if ide in ("all", "universal", "cursor", "codex"):
        uni_skill = root / ".agents" / "skills" / "wannado-wce" / "SKILL.md"
        uni_skill.parent.mkdir(parents=True, exist_ok=True)
        uni_skill.write_text(skill_text, encoding="utf-8")
        written["universal_skill"] = uni_skill

    if ide in ("all", "antigravity"):
        ag_skill = root / ".agent" / "skills" / "wannado-wce" / "SKILL.md"
        ag_skill.parent.mkdir(parents=True, exist_ok=True)
        ag_skill.write_text(skill_text, encoding="utf-8")
        written["antigravity_skill"] = ag_skill

    if ide in ("all", "cursor"):
        cursor_rule = root / ".cursor" / "rules" / "wannado-wce.mdc"
        cursor_rule.parent.mkdir(parents=True, exist_ok=True)
        cursor_rule.write_text(
            (TEMPLATES_DIR / "cursor_wannado_wce.mdc").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        written["cursor_rule"] = cursor_rule

    if ide in ("all", "claude"):
        cl_skill = root / ".claude" / "skills" / "wannado-wce" / "SKILL.md"
        cl_skill.parent.mkdir(parents=True, exist_ok=True)
        cl_skill.write_text(skill_text, encoding="utf-8")
        written["claude_skill"] = cl_skill

        claude_md = _upsert_marked_block(
            root / "CLAUDE.md",
            (TEMPLATES_DIR / "CLAUDE.md").read_text(encoding="utf-8"),
        )
        written["claude_md"] = claude_md

    if ide in ("all", "universal", "cursor", "codex", "antigravity"):
        agents_md = _upsert_marked_block(
            root / "AGENTS.md",
            (TEMPLATES_DIR / "AGENTS.md").read_text(encoding="utf-8"),
        )
        written["agents_md"] = agents_md

    return written


__all__ = [
    "AGENT_KIT_DIR",
    "install_agent_kit",
    "load_skill_text",
]
