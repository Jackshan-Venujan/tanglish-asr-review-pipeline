"""Load config.yaml and resolve every path against the folder the config file lives in."""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = path.parent
    cfg["root"] = root
    cfg["paths"] = {k: _resolve(v, root) for k, v in (cfg.get("paths") or {}).items()}
    ls = cfg.setdefault("labelstudio", {})
    ls["document_root"] = _resolve(ls.get("document_root", "."), root)
    for section in ("extract", "transcribe"):
        cfg.setdefault(section, {})
    return cfg


def _resolve(value, root: Path) -> Path:
    p = Path(str(value)).expanduser()
    return (p if p.is_absolute() else root / p).resolve()
