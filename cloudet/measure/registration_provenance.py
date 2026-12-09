"""Describe and check the registration used by a reduction."""

from __future__ import annotations

from pathlib import Path
from cloudet.data.registration_files import transforms_path
from cloudet.data.registration_files import covariance_path
from cloudet.data.pose_files import lone_scan
from cloudet.data.files import file_digest_if_readable as source_digest
from cloudet.data.formats import TRANSFORMS, load_payload


def registration_record(root: str | Path) -> dict:
    """What registration a reduction used: transforms.json's date and both files' hashes."""

    transform = transforms_path(root)
    try:
        created = load_payload(transform, TRANSFORMS).get("created")
    except (OSError, ValueError):
        created = None
    return {"created": created, "transforms_sha256": source_digest(transform),
            "covariance_sha256": source_digest(covariance_path(root))}


def reduction_registration_stale(geometry: dict, root: str | Path) -> str | None:
    """Why a geometry.json made across scans no longer matches the project, or None: its registration
    changed, or a group it used was saved again (a refit). A geometry.json without these records
    (single scan) is never stale."""
    unc = (geometry.get("uncertainty") or {}) if isinstance(geometry, dict) else {}
    used = unc.get("registration")
    if not used:
        return None
    root = Path(root)
    changed = [label for label, (rel, sha) in (unc.get("groups") or {}).items() if source_digest(root / rel) != sha]
    if changed:
        return f"groups saved again since: {', '.join(changed)}; run cloudet reduce again"
    sources = unc.get("face_sources") or {}
    changed = [label for label, (rel, sha) in sources.items() if source_digest(root / rel) != sha]
    if changed:
        return f"face sources changed since: {', '.join(changed)}; run cloudet reduce again"
    now = registration_record(root)
    if used.get("transforms_sha256") is None:  # made without a registration (one scan, held fixed)
        if now["transforms_sha256"] is not None:
            return f"a registration was made since ({now['created']}); run cloudet reduce again"
        lone = unc.get("lone_scan")
        if lone is not None and lone_scan(root) != lone:
            return f"the scan held fixed ({lone}) is no longer the project's only enabled scan; run cloudet reduce again"
        return None
    if now["transforms_sha256"] is None:
        return "the project has no registration any more (transforms.json missing)"
    if (used.get("transforms_sha256"), used.get("covariance_sha256")) != (now["transforms_sha256"], now["covariance_sha256"]):
        return (f"the registration changed since (used {used.get('created')}, now {now['created']}); "
                "run cloudet reduce again")
    return None
