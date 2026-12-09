"""List the Mark circles and the sticker observations they produce."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from cloudet.data.files import project_writer
from cloudet.data.group_files import scan_group_docs
from cloudet.data.layout import scan_dir
from cloudet.data.markers import (
    STICKER_CLASS, ChangedMeanwhile, MarkerSet, load_markers, manual_digest_now, save_markers,
)
from cloudet.mark.stickers import (
    RIM_FINISH_FAILED_WARNING, StickerMerge, circles_from_docs, dot_warnings,
    is_marker_circle, marker_point, merge_stickers, rim_check_warnings, select_features,
)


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
    from cloudet.data.store import load_settings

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


def export_markers(root: str | Path, merged: StickerMerge, *, based_on: str | None = None) -> Path:
    """Save ``merged.markers`` of :func:`sticker_table`: the stickers of the
    exported scans replaced, with the hand-entered markers it was given.

    ``based_on``: the fingerprint (:func:`cloudet.data.markers.manual_digest`) of markers.json's
    hand-entered observations those markers were made from; when the file holds others now (the reference
    points saved meanwhile, in another window), :class:`ChangedMeanwhile` and nothing is written."""
    with project_writer(root):
        if based_on is not None and manual_digest_now(root) != based_on:
            raise ChangedMeanwhile("markers.json's cones changed since Mark read them (saved from another window?): "
                                   "markers.json was not written")
        return save_markers(root, merged.markers)


def manual_changes(old: Sequence, new: Sequence) -> tuple[int, int, int]:
    """``(added, changed, removed)`` hand-entered observations from ``old`` to
    ``new``, by (scan, marker, class)."""
    a = {(o.scan, o.marker, o.kind): o for o in old}
    b = {(o.scan, o.marker, o.kind): o for o in new}
    return (len(b.keys() - a.keys()), sum(1 for k in a.keys() & b.keys() if a[k] != b[k]), len(a.keys() - b.keys()))
