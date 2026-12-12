"""JSON helpers shared by every stage: UTF-8 (Tamil text kept readable) and atomic writes (no half-written files)."""
from __future__ import annotations

import json
import os
from pathlib import Path


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data, indent: int = 2) -> Path:
    """Write to <name>.tmp then rename over the target, so an interrupted run never corrupts the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent, default=str)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return path


def rel_path(path: str | Path, root: str | Path) -> str:
    """Path relative to root (POSIX style) when it is inside root, else the absolute path."""
    path, root = Path(path).resolve(), Path(root).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()
