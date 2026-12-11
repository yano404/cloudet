"""Exact Check records indexed by adjustment identity."""

from pathlib import Path

from cloudet.data.files import write_atomic
from cloudet.data.formats import CHECK, load_payload
from cloudet.data.osfiles import glob_files
from cloudet.data.registration_files import registration_dir

CHECK_VERSION = 1
CHECK_FILENAME = "leave_one_out.json"


def _valid_id(value) -> bool:
    return isinstance(value, str) and value.replace("-", "").replace("_", "").isalnum()


def leave_one_out_path(root: str | Path, adjustment_id: str) -> Path:
    """Return the Check record path shared by all copies of an adjustment."""
    if not _valid_id(adjustment_id):
        raise ValueError("Check needs a saved adjustment with an ID.")
    return registration_dir(root) / "checks" / f"leave_one_out_{adjustment_id}.json"


def _read_check(path: Path) -> dict | None:
    try:
        payload = load_payload(path, CHECK)
    except (OSError, ValueError):
        return None
    return payload if payload.get("version") == CHECK_VERSION else None


def check_for_adjustment(root: str | Path, adjustment_id: str) -> dict | None:
    """Read the matching Check, including records stored by older versions."""
    if not _valid_id(adjustment_id):
        return None
    current = _read_check(leave_one_out_path(root, adjustment_id))
    if current and current.get("adjustment_id") == adjustment_id:
        return current
    folder = registration_dir(root)
    old_paths = [folder / CHECK_FILENAME, folder / "previous" / CHECK_FILENAME]
    old_paths.extend(sorted(glob_files(folder, "leave_one_out_*.json")))
    for path in old_paths:
        if path.name.endswith(".bak.json"):
            continue
        payload = _read_check(path)
        if payload and payload.get("adjustment_id") == adjustment_id:
            return payload
    return None


def retain_check(root: str | Path, source: Path) -> None:
    """Keep a Check in the record index before discarding an old adjustment copy."""
    payload = _read_check(source)
    if payload and _valid_id(payload.get("adjustment_id")):
        target = leave_one_out_path(root, payload["adjustment_id"])
        if not target.exists():
            write_atomic(target, lambda handle: handle.write(source.read_bytes()), sync=True)
