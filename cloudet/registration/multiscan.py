"""Multi-scan Cloudet projects: one single-scan project per scan, bundled.

Layout::

    <root>/
      scans.json                 the scans (cloudet.registration.scans)
      registration/markers.json  marker observations (stickers exported here)
      settings.json              picker settings shared by all scans
      scans/<scan_id>/           Register phase (markers / stickers)
        manifest.json  groups/  cache/
      measure/<scan_id>/         Measure phase (detector faces)
        manifest.json  groups/   (display / pick cache: scans/<id>/cache/)

A folder with ``scans.json`` opens as a multi-scan project in the GUI, and so
does a new folder (no ``manifest.json`` or saved groups); ``scans.json`` is
written when the first scans are added. Clouds stay where they are
(``scans.json`` holds paths relative to the root). Only a folder of the older
single-scan layout opens as a single-scan project. The per-scan folders are
read and written by the unchanged single-project code. Register and Measure
keep separate groups; both reuse the Register scan's ``cache/``.

This module holds the GUI-independent parts: adding scans, importing an
existing single-scan project, the "unsaved groups" fingerprint, and the
sticker table and export over all scans (from the saved group JSON, no point
clouds).
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from cloudet.project.files import project_writer
from cloudet.core.neighbors import display_xyz
from cloudet.core.plyio import read_ply_count, read_ply_xyz
from cloudet.project.spatial_cache import load_display_xyz, save_display_xyz
from cloudet.project.store import load_manifest
from cloudet.project.group_files import scan_group_docs
from cloudet.registration.markers import MarkerSet, load_markers, markers_doc, markers_path, save_markers
from cloudet.registration.scans import (
    Scan,
    ScanSet,
    natural_key,
    load_scans,
    resolve_cloud_path,
    save_scans,
    scan_set_from_files,
    scans_path,
)
from cloudet.registration.stickers import (
    dot_warnings,
    rim_check_warnings,
    RIM_FINISH_FAILED_WARNING,
    STICKER_CLASS,
    StickerMerge,
    circles_from_docs,
    is_marker_circle,
    marker_point,
    merge_stickers,
    select_features,
)
from cloudet.project.osfiles import copy_tree, glob_files, list_dir

from cloudet.project.layout import (  # noqa: F401  (re-exported for registration's callers)
    MEASURE_SUBDIR,
    PHASE_MEASURE,
    PHASE_REGISTER,
    SCANS_SUBDIR,
    measure_dir,
    phase_dir,
    scan_dir,
)
from cloudet.project.formats import MARKERS, load_payload
from cloudet.project.files import read_json
from cloudet.project.records import preserve_legacy_record

__all__ = [
    "MEASURE_SUBDIR",
    "PHASE_MEASURE",
    "PHASE_REGISTER",
    "SCANS_SUBDIR",
    "MarkerRow",
    "StickerRow",
    "add_scans",
    "import_single_project",
    "is_multiscan",
    "is_new_project",
    "measure_dir",
    "phase_dir",
    "ply_files_in",
    "propose_scans",
    "build_scan_caches",
    "scan_display_xyz",
    "scan_dir",
    "check_manual_markers",
    "manual_observations",
    "sticker_table",
    "marker_rows",
    "write_markers",
    "export_markers",
    "manual_changes",
]



def is_multiscan(root: str | Path) -> bool:
    return scans_path(root).is_file()


def is_new_project(root: str | Path) -> bool:
    """No ``scans.json``, ``manifest.json`` or saved groups (settings may exist)."""
    root = Path(root)
    return not (
        scans_path(root).is_file()
        or (root / "manifest.json").is_file()
        or any(glob_files(root / "groups", "group_*.json"))
    )


def ply_files_in(folder: str | Path) -> list[Path]:
    """The ``*.ply`` files directly in ``folder``, in natural order."""
    files = [p for p in list_dir(folder) if p.is_file() and p.suffix.lower() == ".ply"]
    return sorted(files, key=natural_key)


def propose_scans(
    root: str | Path, files: Iterable[str | Path], existing: ScanSet | None = None
) -> list[Scan]:
    """Scans for ``files`` to add to ``existing`` (not written).

    Ids come from the file names (see ``scan_set_from_files``), made unique
    against ``existing``; files already in ``existing`` are skipped. The
    first scan of an empty project is the fixed one. ``n_points`` is read
    from the PLY headers.
    """
    root = Path(root)
    existing = existing or ScanSet()
    seen = {resolve_cloud_path(root, s).resolve() for s in existing}
    new: list[Path] = []
    for f in map(Path, files):
        if f.resolve() not in seen:
            seen.add(f.resolve())
            new.append(f)
    if not new:
        return []
    used = set(existing.ids())
    out = []
    for s in scan_set_from_files(root, new, fixed_first=len(existing) == 0):
        sid, k = s.id, 2
        while sid in used:
            sid, k = f"{s.id}_{k}", k + 1
        used.add(sid)
        path = resolve_cloud_path(root, s)
        try:
            n = read_ply_count(path)
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f"{path.name}: not a readable PLY ({e})") from e
        out.append(replace(s, id=sid, n_points=n))
    return out


def scan_display_xyz(
    root: str | Path,
    scan: Scan,
    *,
    voxel_size: float,
    max_points: int,
    backend: str,
    on_decimate=None,
    cache: bool = True,
) -> np.ndarray:
    """Display points of ``scan`` (the cache its own folder uses when it is open).

    On a cache miss the full cloud is read once, decimated and cached;
    ``on_decimate(n_points)`` is called before that.
    """
    cloud = resolve_cloud_path(root, scan)
    d = scan_dir(root, scan.id)
    n = scan.n_points if scan.n_points is not None else read_ply_count(cloud)
    kw = dict(voxel_size=voxel_size, max_points=max_points, backend=backend)
    xyz = load_display_xyz(d, n, cloud, write_metadata=cache, **kw)
    if xyz is not None:
        return xyz
    if on_decimate is not None:
        on_decimate(n)
    full = read_ply_xyz(cloud)
    xyz = display_xyz(full, voxel_size, max_points, backend=backend)
    if cache:
        save_display_xyz(d, xyz, cloud, len(full), **kw)
    return xyz


def build_scan_caches(root: str | Path, scan: Scan, *, settings=None, force: bool = False) -> dict:
    """Write the display points and pick index of ``scan`` where the GUI looks for them.

    The first switch to a scan then only loads them (``cloudet cache``). The
    cloud is read only if something is missing (or ``force``). Returns
    ``{"display": "cached" | "built", "grid": "cached" | "built", "n_points": n}``.
    """
    from cloudet.core.neighbors import VoxelHashGrid
    from cloudet.project.spatial_cache import save_voxel_grid, voxel_grid_cache_fresh
    from cloudet.project.store import load_settings

    settings = settings if settings is not None else load_settings(root, warn=lambda *_: None)
    v = settings.view
    kw = dict(voxel_size=float(v.display_voxel_size_mm), max_points=int(v.display_max_points),
              backend=v.display_downsample_backend)
    cell = VoxelHashGrid.cell_size_for_radius(settings.detection.local_radius_mm)
    cloud = resolve_cloud_path(root, scan)
    d = scan_dir(root, scan.id)
    n = scan.n_points if scan.n_points is not None else read_ply_count(cloud)
    out = {"display": "cached", "grid": "cached", "n_points": int(n)}
    full = None
    if force or load_display_xyz(d, n, cloud, **kw) is None:
        full = read_ply_xyz(cloud)
        xyz = display_xyz(full, kw["voxel_size"], kw["max_points"], backend=kw["backend"])
        if save_display_xyz(d, xyz, cloud, len(full), **kw) is None:
            raise OSError(f"{scan.id}: could not write the display points under {d}")
        out["display"] = "built"
    if force or not voxel_grid_cache_fresh(d, cloud, n, cell):
        full = read_ply_xyz(cloud) if full is None else full
        if save_voxel_grid(d, VoxelHashGrid(full, cell_size=cell), cloud) is None:
            raise OSError(f"{scan.id}: could not write the pick index under {d}")
        out["grid"] = "built"
    if full is not None:
        out["n_points"] = int(len(full))
    return out


def add_scans(root: str | Path, new: Sequence[Scan]) -> ScanSet:
    """Append ``new`` to ``<root>/scans.json`` (created if missing) and make their folders."""
    existing = load_scans(root)
    if existing is None:
        existing = ScanSet()
    from cloudet.registration.scans import DevicePosition

    positions = list(existing.positions)
    added = []
    for scan in new:
        if not scan.position_key:
            number = re.search(r"_(\d+)[a-z]*$", scan.id)
            name = f"位置 {number[1]}" if number else scan.id
            pos = DevicePosition.create(name, f"scan added ({scan.id})")
            positions.append(pos)
            scan = replace(scan, position_id=pos.id)
        added.append(scan)
    scans = ScanSet([*existing, *added], tuple(positions))
    save_scans(root, scans)
    for s in new:
        scan_dir(root, s.id).mkdir(parents=True, exist_ok=True)
    return scans


def _json_default(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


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
    if not any(glob_files(src / "groups", "group_*.json")):
        raise ValueError(f"{src}: no groups/group_*.json (not a Cloudet project?)")
    manifest = load_manifest(src) or {}
    n_src = (manifest.get("source") or {}).get("n_points")
    if expected_n_points is not None and n_src is not None and int(n_src) != int(expected_n_points):
        raise ValueError(
            f"{src}: made on a cloud of {int(n_src):,} points, scan {scan_id} has {int(expected_n_points):,}"
        )
    dest = scan_dir(root, scan_id)
    if any(glob_files(dest / "groups", "group_*.json")):
        raise FileExistsError(f"scan {scan_id} already has groups in {dest}")
    if dest.resolve() == src.resolve():
        raise ValueError("source and target are the same folder")
    dest.mkdir(parents=True, exist_ok=True)
    copy_tree(src / "groups", dest / "groups", dirs_exist_ok=True)
    for name in ("manifest.json", "recipe.json"):
        if (src / name).is_file():
            shutil.copy2(src / name, dest / name)
    if (src / "cache").is_dir():
        copy_tree(src / "cache", dest / "cache", dirs_exist_ok=True)
    return dest


@dataclass
class StickerRow:
    """One saved circle of one scan, as listed in the Markers panel."""

    scan: str
    source: str  # "<group name>/cir<index>"
    name: str | None
    name_auto: bool
    center: tuple[float, float, float] | None  # marker point (top of the silver dot); None: not measured
    diameter_mm: float
    height_mm: float | None  # black-print height (normal_offset_mm): a quality value
    sigma_mm: float | None
    mismatch: float | None
    status: str
    warnings: list[str]
    used: bool
    export_name: str | None = None
    n_scans: int = 0
    dot_height_mm: float | None = None  # h_dot: the silver dot above the local face
    dot_n: int | None = None
    selected: bool = False  # passes the export selection (Φ, status)
    group_id: int | None = None  # where the circle is (the Markers panel opens it)
    circle_index: int | None = None


def _circles_of(docs: list[dict]):
    """(group name/cir<index>, circle json) of every circle in ``docs``."""
    for doc in docs:
        gname = str(doc.get("name", f"G{doc.get('group_id')}"))
        for c in (doc.get("fit") or {}).get("circles") or []:
            yield f"{gname}/cir{int(c.get('circle_index', 0))}", c


def _exported(c: dict, select) -> bool:
    """Exported: selected (Φ, status), its rim-fit finish not failed and with a marker point."""
    finished = not (c.get("rim_finish") or {}).get("failed")
    return bool(select(c)) and finished and marker_point(c) is not None


def _rows_of(scan: str, docs: list[dict], select, centre_warning_mm: float) -> list[StickerRow]:
    rows = []
    gid_of = {id(c): doc.get("group_id") for doc in docs for c in (doc.get("fit") or {}).get("circles") or []}
    for source, c in _circles_of(docs):
        if not is_marker_circle(c):  # other circles of the scan are not markers
            continue
        q = c.get("feature_quality") if isinstance(c.get("feature_quality"), dict) else {}
        name = c.get("name")
        top = marker_point(c)
        finish_failed = (c.get("rim_finish") or {}).get("failed")
        rows.append(StickerRow(
            scan=scan,
            source=source,
            name=name.strip() if isinstance(name, str) and name.strip() else None,
            name_auto=bool(c.get("name_auto")),
            center=top,
            diameter_mm=float(c.get("diameter_mm", 0.0)),
            height_mm=q.get("feature_height_mm", c.get("normal_offset_mm")),
            sigma_mm=q.get("center_sigma_mm", c.get("center_sigma_mm")),
            mismatch=q.get("mismatch"),
            status=str(c.get("status") or ""),
            dot_height_mm=(c.get("dot") or {}).get("height_mm"),
            dot_n=(c.get("dot") or {}).get("n_dot"),
            warnings=list(q.get("warnings") or []) + dot_warnings(c) + rim_check_warnings(c, centre_warning_mm=centre_warning_mm) + (
                [RIM_FINISH_FAILED_WARNING.format(why=finish_failed)] if finish_failed else []),
            used=_exported(c, select),
            selected=bool(select(c)),
            group_id=None if gid_of.get(id(c)) is None else int(gid_of[id(c)]),
            circle_index=int(c.get("circle_index", 0)),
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
    manual: Sequence | None = None,
    unreadable: Mapping[str, Mapping] | None = None,
) -> tuple[list[StickerRow], StickerMerge]:
    """Circles of all scans, and the markers :func:`export_markers` would write.

    ``docs`` overrides the saved group documents of some scans (the open
    scan's unsaved state). Circles passing :func:`select_features` are
    exported; the stickers of every scan in ``scan_ids`` are replaced, except a scan with a group that cannot be
    read: none of its circles are written and its stickers in markers.json are kept as they are (a group not read
    never removes what an earlier export wrote).
    ``manual``: the hand-entered (non-sticker) observations to write with
    them (entered but not exported yet); None: those of markers.json.
    ``unreadable``: for a scan given in ``docs``, its groups that cannot be read (id -> why: the caller's view
    of the disk); a scan read here finds its own.
    """
    select = select_features(diameter_mm, include_warned=include_warned)
    docs = dict(docs or {})
    rows: list[StickerRow] = []
    circles = []
    skipped: list[str] = []
    held: list[str] = []  # scans with a group that cannot be read: their stickers in markers.json kept as they are
    from cloudet.project.store import load_settings

    centre_warning_mm = load_settings(root).markers.centre_warning_mm
    for sid in scan_ids:
        if sid in docs:
            d, bad = docs[sid], dict((unreadable or {}).get(sid) or {})
        else:
            d, bad = scan_group_docs(scan_dir(root, sid))
        if bad:
            held.append(sid)
            skipped += [f"{sid}: group {gid} cannot be read ({why}); none of {sid}'s circles are written and its "
                        "stickers in markers.json are kept as they are" for gid, why in sorted(bad.items())]
        scan_rows = _rows_of(sid, d, select, centre_warning_mm)
        if sid in held:
            for r in scan_rows:
                if r.used:
                    r.used = False
                    r.warnings.append(f"not exported: a group of {sid} cannot be read (its stickers in markers.json "
                                      "are kept as they are)")
        else:
            circles += circles_from_docs(d, sid, select=lambda c: _exported(c, select))
        rows += scan_rows
    existing = load_markers(root)
    replaced = [sid for sid in scan_ids if sid not in held]
    merged = merge_stickers(circles, existing, sigma_mm=sigma_mm, scans=replaced)
    merged.replaced_scans = frozenset(replaced)
    if manual is not None:
        stickers = [o for o in merged.markers.observations if o.kind == STICKER_CLASS]
        merged.markers = MarkerSet(list(manual) + stickers, sigma_mm=merged.markers.sigma_mm)
    merged.warnings[:0] = skipped  # shown with the marker table and before export
    # Every selected circle that is not exported is said before export, with why.
    dropped = [f"{r.scan} {r.source}" + (f" {r.name}" if r.name else "")
               + f" ({next((w for w in r.warnings if 'not exported' in w), 'no marker point')})"
               for r in rows if r.selected and not r.used and r.scan not in held]
    if dropped:
        merged.warnings.append(
            f"{len(dropped)} selected circle(s) are not exported (an earlier export of them is "
            "removed): " + "; ".join(dropped)
        )
    warned = [f"{r.scan} {r.source}" + (f" {r.name}" if r.name else "")
              + " (" + "; ".join(r.warnings) + ")"
              for r in rows if r.used and r.warnings]
    if warned:  # each row's Status gives its warnings: a note
        merged.notes.append(f"{len(warned)} circle(s) exported with warnings: " + "; ".join(warned))
    seen = {r["name"]: len(r["scans"]) for r in merged.rows}
    for r in rows:
        if r.used:
            r.export_name = merged.names.get((r.scan, r.source))
            r.n_scans = seen.get(r.export_name, 0)
    return rows, merged


@dataclass
class MarkerRow:
    """One row of the Markers panel: a sticker circle of a scan, or an
    observation of another class (cones, …) from markers.json."""

    kind: str  # the class: "sticker", "cone", …
    scan: str
    name: str
    xyz: tuple[float, float, float] | None  # None: a sticker without its marker point
    use: bool  # stickers: exported and not set unused; others: markers.json "use"
    note: str
    n_scans: int  # scans whose used observations have this name
    sticker: StickerRow | None = None  # the circle, for stickers
    residual_mm: float | None = None  # 3-D, from the last adjustment (transforms.json)
    residual_normal_mm: float | None = None  # stickers: along the face normal
    residual_tangent_mm: float | None = None  # stickers: in the face


def marker_rows(rows: list[StickerRow], merged: StickerMerge, transforms: dict | None = None) -> list[MarkerRow]:
    """The Markers panel's rows: ``rows`` / ``merged`` of :func:`sticker_table`
    (stickers as they would be exported, the other classes as markers.json
    has them) with the residuals of the adjustment ``transforms`` (the
    transforms.json document) where it has the observation."""
    obs = merged.markers.observations
    scans_of: dict[str, set[str]] = {}
    for o in obs:
        if o.use:
            scans_of.setdefault(o.marker, set()).add(o.scan)
    stickers = {(o.scan, o.marker): o for o in obs if o.kind == STICKER_CLASS}
    residual = {(d.get("scan"), d.get("marker"), d.get("kind")): d
                for d in (transforms or {}).get("observations") or []}

    def with_residual(row: MarkerRow) -> MarkerRow:
        d = residual.get((row.scan, row.name, row.kind))
        if d is not None:
            row.residual_mm = float(np.linalg.norm(d.get("residual_mm") or [0.0, 0.0, 0.0]))
            row.residual_normal_mm = d.get("residual_normal_mm")
            row.residual_tangent_mm = d.get("residual_tangent_mm")
        return row

    out = []
    for r in rows:
        o = stickers.get((r.scan, r.export_name)) if r.used else None
        out.append(with_residual(MarkerRow(
            kind=STICKER_CLASS, scan=r.scan, name=r.export_name or r.name or "", xyz=None if r.center is None else tuple(r.center),
            use=o is not None and o.use, note="" if o is None else o.note,
            n_scans=len(scans_of.get(r.export_name, ())) if r.used else 0, sticker=r,
        )))
    for o in obs:
        if o.kind != STICKER_CLASS:
            out.append(with_residual(MarkerRow(
                kind=o.kind, scan=o.scan, name=o.marker, xyz=tuple(o.xyz), use=o.use, note=o.note,
                n_scans=len(scans_of.get(o.marker, ())),
            )))
    return out


def write_markers(root: str | Path, markers: MarkerSet) -> Path:
    """Save ``registration/markers.json`` (the previous file kept as ``.bak``). Nothing is written when the file
    already holds exactly this (Mark's every save writes it: an unchanged save must not overwrite the ``.bak`` of
    the last real change)."""
    with project_writer(root):
        path = markers_path(root)
        if path.is_file():
            preserve_legacy_record(path, MARKERS)
            same = load_payload(path, MARKERS) == markers_doc(markers)
            if same and "format" in read_json(path):
                return path
            if not same:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
        return save_markers(root, markers)


def export_markers(root: str | Path, merged: StickerMerge, *, based_on: str | None = None) -> Path:
    """Save ``merged.markers`` of :func:`sticker_table`: the stickers of the
    exported scans replaced, with the hand-entered markers it was given.

    ``based_on``: the fingerprint (:func:`cloudet.registration.markers.manual_digest`) of markers.json's
    hand-entered observations those markers were made from; when the file holds others now (the reference
    points saved meanwhile, in another window), :class:`ChangedMeanwhile` and nothing is written."""
    with project_writer(root):
        from cloudet.registration.markers import ChangedMeanwhile, manual_digest_now

        if based_on is not None and manual_digest_now(root) != based_on:
            raise ChangedMeanwhile("markers.json's cones changed since Mark read them (saved from another window?): "
                                   "markers.json was not written")
        return write_markers(root, merged.markers)


def manual_changes(old: Sequence, new: Sequence) -> tuple[int, int, int]:
    """``(added, changed, removed)`` hand-entered observations from ``old`` to
    ``new``, by (scan, marker, class)."""
    a = {(o.scan, o.marker, o.kind): o for o in old}
    b = {(o.scan, o.marker, o.kind): o for o in new}
    return (len(b.keys() - a.keys()), sum(1 for k in a.keys() & b.keys() if a[k] != b[k]), len(a.keys() - b.keys()))


# --- manually entered markers (contact-probe cones, …) -------------------------
#
# Every observation that is not a sticker is entered by hand (or pasted / read
# from CSV): the GUI edits that whole list at once and writes it with the
# stickers (sticker_table(manual=...) → export_markers). Stickers come from
# the fitted circles and are never edited here.


def manual_observations(root: str | Path) -> list:
    """The hand-entered (non-sticker) observations of ``markers.json``."""
    ms = load_markers(root)
    return [] if ms is None else [o for o in ms.observations if o.kind != STICKER_CLASS]


def known_scan_ids(scans) -> list[str]:
    """The scans a hand-entered observation may name: every scan of scans.json, enabled or not (a scan left out
    of registration keeps its observations). The one definition, for markers.json and the reference points."""
    return [] if scans is None else [s.id for s in scans.scans]


def check_manual_markers(root: str | Path, manual: Sequence) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for replacing the hand-entered observations by ``manual``.

    Errors: class ``sticker`` (stickers come from the fitted circles), a scan
    not in ``scans.json``, a scan observing one marker twice (also against
    its stickers). Warnings: a hand-entered marker whose scans disagree by
    more than 1 mm (check the name, scan id and coordinate frame).
    """
    from cloudet.registration.checks import check_markers
    from cloudet.registration.polyworks_cones import is_polyworks_cones, source_file

    scans = load_scans(root)
    known = set(known_scan_ids(scans))
    errors, warnings = [], []
    position_ids = {p.id for p in scans.positions} if scans is not None else set()
    for o in manual:
        if o.kind == STICKER_CLASS:
            errors.append(f"{o.scan}/{o.marker}: class 'sticker' comes from the fitted circles; use another class")
        retained_file = o.kind == "cone" and is_polyworks_cones(source_file(o.source))
        if o.scan not in known and o.position_id not in position_ids and not retained_file:
            errors.append(f"{o.scan}/{o.marker}: scan {o.scan!r} is not in scans.json")
    stickers = [o for o in (load_markers(root) or MarkerSet()).observations if o.kind == STICKER_CLASS]
    combined = MarkerSet(list(manual) + stickers)
    names = {o.marker for o in manual}
    for issue in check_markers(combined, scans):
        if issue.code == "duplicate_observation" and issue.marker in names:
            errors.append(issue.message)
        elif issue.code == "marker_disagreement" and issue.marker in names:
            warnings.append(issue.message)
    return errors, warnings


