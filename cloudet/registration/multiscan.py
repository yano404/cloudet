"""Multi-scan Cloudet projects: one single-scan project per scan, bundled.

Layout::

    <root>/
      scans.json                 the scans (cloudet.registration.scans)
      registration/markers.json  marker observations (stickers exported here)
      settings.json              picker settings shared by all scans
      scans/<scan_id>/           an ordinary single-scan project
        manifest.json  groups/  cache/

A folder with ``scans.json`` opens as a multi-scan project in the GUI; the
per-scan folders are read and written by the unchanged single-project code.
This module holds the GUI-independent parts: importing an existing
single-scan project, the "unsaved groups" fingerprint, and the sticker table
and export over all scans (from the saved group JSON, no point clouds).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from cloudet.project.store import _jsonable_fit_summary, load_group_docs, load_manifest
from cloudet.registration.markers import load_markers, markers_path, save_markers
from cloudet.registration.scans import scans_path
from cloudet.registration.stickers import (
    STICKER_CLASS,
    StickerMerge,
    circles_from_docs,
    merge_stickers,
    select_features,
)

__all__ = [
    "SCANS_SUBDIR",
    "StickerRow",
    "groups_fingerprint",
    "import_single_project",
    "is_multiscan",
    "live_group_docs",
    "load_scan_docs",
    "scan_dir",
    "sticker_table",
    "write_stickers",
]

SCANS_SUBDIR = "scans"


def is_multiscan(root: str | Path) -> bool:
    return scans_path(root).is_file()


def scan_dir(root: str | Path, scan_id: str) -> Path:
    return Path(root) / SCANS_SUBDIR / scan_id


def load_scan_docs(root: str | Path, scan_id: str) -> list[dict]:
    """Saved group documents of one scan ([] if it has none yet)."""
    d = scan_dir(root, scan_id)
    if not (d / "groups").is_dir():
        return []
    return load_group_docs(d)


def live_group_docs(groups: Sequence[dict]) -> list[dict]:
    """GUI groups as group documents (what Save All would write, minus files)."""
    return [
        {"group_id": int(g["id"]), "name": str(g["name"]), "fit": _jsonable_fit_summary(g.get("fit"))}
        for g in groups
    ]


def _json_default(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def groups_fingerprint(groups: Sequence[dict]) -> str:
    """Digest of the saved content of GUI groups (ids, names, members, fits)."""
    h = hashlib.sha1()
    for g in sorted(groups, key=lambda g: int(g["id"])):
        h.update(json.dumps([int(g["id"]), str(g["name"])]).encode())
        idx = g.get("indices")
        h.update(np.asarray([] if idx is None else idx, dtype=np.int64).tobytes())
        fit = _jsonable_fit_summary(g.get("fit"))
        h.update(json.dumps(fit, sort_keys=True, default=_json_default).encode())
    return h.hexdigest()


def import_single_project(
    root: str | Path,
    scan_id: str,
    source: str | Path,
    *,
    expected_n_points: int | None = None,
) -> Path:
    """Copy a single-scan project (manifest, groups, recipe, cache) to ``scans/<scan_id>``.

    Refuses when the target already has groups, and when the project was
    made on a cloud of a different size than ``expected_n_points`` (group
    point indices would not match the scan).
    """
    src = Path(source)
    if not list((src / "groups").glob("group_*.json")):
        raise ValueError(f"{src}: no groups/group_*.json (not a Cloudet project?)")
    manifest = load_manifest(src) or {}
    n_src = (manifest.get("source") or {}).get("n_points")
    if expected_n_points is not None and n_src is not None and int(n_src) != int(expected_n_points):
        raise ValueError(
            f"{src}: made on a cloud of {int(n_src):,} points, scan {scan_id} has {int(expected_n_points):,}"
        )
    dest = scan_dir(root, scan_id)
    if list((dest / "groups").glob("group_*.json")):
        raise FileExistsError(f"scan {scan_id} already has groups in {dest}")
    if dest.resolve() == src.resolve():
        raise ValueError("source and target are the same folder")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "groups", dest / "groups", dirs_exist_ok=True)
    for name in ("manifest.json", "recipe.json"):
        if (src / name).is_file():
            shutil.copy2(src / name, dest / name)
    if (src / "cache").is_dir():
        shutil.copytree(src / "cache", dest / "cache", dirs_exist_ok=True)
    return dest


@dataclass
class StickerRow:
    """One saved circle of one scan, as listed in the Markers panel."""

    scan: str
    source: str  # "<group name>/cir<index>"
    name: str | None
    name_auto: bool
    center: tuple[float, float, float]
    diameter_mm: float
    height_mm: float | None
    sigma_mm: float | None
    mismatch: float | None
    status: str
    warnings: list[str]
    used: bool
    export_name: str | None = None
    n_scans: int = 0


def _rows_of(scan: str, docs: list[dict], select) -> list[StickerRow]:
    rows = []
    for doc in docs:
        gname = str(doc.get("name", f"G{doc.get('group_id')}"))
        for c in (doc.get("fit") or {}).get("circles") or []:
            q = c.get("feature_quality") if isinstance(c.get("feature_quality"), dict) else {}
            name = c.get("name")
            rows.append(StickerRow(
                scan=scan,
                source=f"{gname}/cir{int(c.get('circle_index', 0))}",
                name=name.strip() if isinstance(name, str) and name.strip() else None,
                name_auto=bool(c.get("name_auto")),
                center=tuple(float(v) for v in c["center"]),
                diameter_mm=float(c.get("diameter_mm", 0.0)),
                height_mm=q.get("feature_height_mm", c.get("normal_offset_mm")),
                sigma_mm=q.get("center_sigma_mm", c.get("center_sigma_mm")),
                mismatch=q.get("mismatch"),
                status=str(c.get("status") or ""),
                warnings=list(q.get("warnings") or []),
                used=bool(select(c)),
            ))
    return rows


def sticker_table(
    root: str | Path,
    scan_ids: Sequence[str],
    docs: Mapping[str, list[dict]] | None = None,
    *,
    diameter_mm: float | None = 20.32,
    include_warned: bool = False,
    sigma_mm: float = 0.1,
) -> tuple[list[StickerRow], StickerMerge]:
    """Circles of all scans, and the merge that :func:`write_stickers` would write.

    ``docs`` overrides the saved group documents of some scans (the open
    scan's unsaved state). Circles passing :func:`select_features` are
    exported; the stickers of every scan in ``scan_ids`` are replaced.
    """
    select = select_features(diameter_mm, include_warned=include_warned)
    docs = dict(docs or {})
    rows: list[StickerRow] = []
    circles = []
    for sid in scan_ids:
        d = docs[sid] if sid in docs else load_scan_docs(root, sid)
        rows += _rows_of(sid, d, select)
        circles += circles_from_docs(d, sid, select=select)
    merged = merge_stickers(circles, load_markers(root), sigma_mm=sigma_mm, scans=scan_ids)
    name_of = {
        (o.scan, o.note): o.marker for o in merged.markers.observations if o.kind == STICKER_CLASS
    }
    seen = {r["name"]: len(r["scans"]) for r in merged.rows}
    for r in rows:
        if r.used:
            r.export_name = name_of.get((r.scan, r.source))
            r.n_scans = seen.get(r.export_name, 0)
    return rows, merged


def write_stickers(root: str | Path, merged: StickerMerge) -> Path:
    """Save ``merged.markers`` as ``registration/markers.json`` (previous file kept as ``.bak``)."""
    path = markers_path(root)
    if path.is_file():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    return save_markers(root, merged.markers)
