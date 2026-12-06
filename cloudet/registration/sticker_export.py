"""Durable record of Mark group saves awaiting a sticker export."""

from pathlib import Path

from cloudet.registration._jsonio import read_json, write_json_atomic


def pending_path(root: str | Path) -> Path:
    return Path(root) / "registration" / "sticker_export_pending.json"


def pending_scans(root: str | Path) -> dict[str, str]:
    try:
        pending = read_json(pending_path(root))
    except FileNotFoundError:
        return {}
    if not isinstance(pending, dict) or any(
        not scan or not isinstance(generation, str) or not generation
        for scan, generation in pending.items()
    ):
        raise ValueError("invalid sticker export record")
    return pending


def save_pending_scans(root: str | Path, pending: dict[str, str]) -> None:
    path = pending_path(root)
    if pending:
        write_json_atomic(path, pending)
    else:
        path.unlink(missing_ok=True)


def pending_export_message(root: str | Path) -> str:
    try:
        pending = pending_scans(root)
    except (OSError, ValueError) as error:
        return f"Sticker export status cannot be read: {error}"
    if pending:
        scans = ", ".join(sorted(pending))
        return f"Sticker export still pending for {scans}. Open Mark and use Save All to retry."
    return ""
