"""Exact Check records indexed by adjustment identity."""

from pathlib import Path

from cloudet.data.files import write_atomic
from cloudet.data.formats import CHECK, load_payload
from cloudet.data.registration_files import registration_dir


def _valid_id(value) -> bool:
    return isinstance(value, str) and value.replace("-", "").replace("_", "").isalnum()


def leave_one_out_path(root: str | Path, adjustment_id: str) -> Path:
    """Return the Check record path shared by all copies of an adjustment."""
    if not _valid_id(adjustment_id):
        raise ValueError("Check needs a saved adjustment with an ID.")
    return registration_dir(root) / "checks" / f"leave_one_out_{adjustment_id}.json"


def _read_check(path: Path) -> dict | None:
    try:
        return load_payload(path, CHECK)
    except (OSError, ValueError):
        return None


def check_for_adjustment(root: str | Path, adjustment_id: str) -> dict | None:
    """Read the Check indexed by the selected adjustment ID."""
    if not _valid_id(adjustment_id):
        return None
    current = _read_check(leave_one_out_path(root, adjustment_id))
    return current if current and current.get("adjustment_id") == adjustment_id else None


def retain_check(root: str | Path, source: Path) -> None:
    """Keep a Check in the record index before discarding an old adjustment copy."""
    target = archived_check_target(root, source)
    if target is not None:
        write_atomic(target, lambda handle: handle.write(source.read_bytes()), sync=True)


def archived_check_target(root, source):
    """Locate the still absent index record needed to retain a Check."""
    payload = _read_check(source)
    if payload and _valid_id(payload.get("adjustment_id")):
        target = leave_one_out_path(root, payload["adjustment_id"])
        if not target.exists():
            return target
    return None
