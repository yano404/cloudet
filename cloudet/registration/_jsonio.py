"""Small JSON helpers shared by the registration inputs/outputs."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

__all__ = ["read_json", "write_json_atomic"]


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON (a leading BOM is tolerated)."""
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json_atomic(path: str | Path, doc: Any) -> Path:
    """Write ``doc`` as indented UTF-8 JSON; the target is replaced atomically.

    Parent directories are created. Non-ASCII text (e.g. Japanese labels) is
    written as-is so the file stays human-editable.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # one name per writer: two processes (two windows on one project) never write into one temporary file
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path
