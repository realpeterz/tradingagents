"""Static investment philosophy context loading."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path


def _iter_paths(value: object) -> Iterable[Path]:
    if not value:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [
            Path(part).expanduser()
            for part in str(value).split(os.pathsep)
            if part.strip()
        ]
    if isinstance(value, Iterable):
        return [Path(str(part)).expanduser() for part in value if str(part).strip()]
    return []


def load_investment_philosophy_context(config: dict | None = None) -> str:
    """Load configured evergreen investment principles for prompt injection."""
    cfg = config or {}
    max_chars = int(cfg.get("investment_philosophy_max_chars") or 12000)
    sections: list[str] = []

    for path in _iter_paths(cfg.get("investment_philosophy_paths")):
        if not path.exists() or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "\n\n[Truncated]"
        sections.append(f"Source: {path.name}\n\n{text}")

    return "\n\n---\n\n".join(sections)
