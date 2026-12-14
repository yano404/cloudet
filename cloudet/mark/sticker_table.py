"""List the Mark circles and the sticker observations they produce."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.data.marker_types import Observation, circle_key, marker_point
from cloudet.data.files import project_writer
from cloudet.data.mark_planes.files import scan_plane_docs
from cloudet.data.layout import scan_dir
from cloudet.data.markers import (
    STICKER_CLASS, ChangedMeanwhile, MarkerSet, load_markers, manual_digest_now, save_markers,
)
from cloudet.data.settings import load_settings
from cloudet.data.photo_matches import load_matches
from cloudet.mark.stickers import (
    RIM_FINISH_FAILED_WARNING, StickerMerge, circles_from_docs, dot_warnings,
    is_marker_circle, merge_stickers, rim_check_warnings, select_features,
)

RESIDUAL_COORDINATE_TOLERANCE_MM = 0.00002  # Stored estimates and residuals are rounded separately.
_READ_EXISTING_MARKERS = object()
_READ_MATCHES = object()


@dataclass
class StickerTableRow:
    """One saved circle of one scan, as listed in the Markers panel."""

    scan: str
    source: str  # "<plane name>/cir<index>"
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
    plane_id: int | None = None  # where the circle is (the Markers panel opens it)
    circle_index: int | None = None

    @property
    def circle_key(self):
        """Look up the observation of this circle independently of its label."""
        return circle_key(self.scan, self.plane_id, self.circle_index)


def _circles_of(docs: list[dict]):
    """Read each circle together with its plane identity and display label."""
    for doc in docs:
        plane_id = doc.get("plane_id")
        name = str(doc.get("name", f"p{plane_id}"))
        for c in (doc.get("fit") or {}).get("circles") or []:
            index = int(c.get("circle_index", 0))
            yield plane_id, index, f"{name}/cir{index}", c


def _exported(c: dict, select) -> bool:
    """Exported: selected (Φ, status), its rim-fit finish not failed and with a marker point."""
    finished = not (c.get("rim_finish") or {}).get("failed")
    return bool(select(c)) and finished and marker_point(c) is not None


def _rows_of(scan: str, docs: list[dict], select, centre_warning_mm: float) -> list[StickerTableRow]:
    rows = []
    for plane_id, circle_index, source, c in _circles_of(docs):
        if not is_marker_circle(c):  # other circles of the scan are not markers
            continue
        q = c.get("feature_quality") if isinstance(c.get("feature_quality"), dict) else {}
        name = c.get("name")
        top = marker_point(c)
        finish_failed = (c.get("rim_finish") or {}).get("failed")
        rows.append(StickerTableRow(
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
            plane_id=plane_id,
            circle_index=circle_index,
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
    existing=_READ_EXISTING_MARKERS,
    restored_observations: frozenset[Observation] = frozenset(),
    settings=None,
    matches=_READ_MATCHES,
) -> tuple[list[StickerTableRow], StickerMerge]:
    """Circles of all scans, and the markers :func:`export_markers` would write.

    A scan with an unreadable plane keeps all its previously exported stickers.
    Supply ``docs`` and ``unreadable`` to preview unsaved planes, and ``manual``
    to preview unsaved reference points.
    """
    select = select_features(diameter_mm, include_warned=include_warned)
    docs = dict(docs or {})
    rows: list[StickerTableRow] = []
    circles = []
    skipped: list[str] = []
    held: list[str] = []  # scans with a plane that cannot be read: their stickers in markers.json kept as they are
    centre_warning_mm = (settings or load_settings(root)).markers.centre_warning_mm
    for sid in scan_ids:
        if sid in docs:
            d, bad = docs[sid], dict((unreadable or {}).get(sid) or {})
        else:
            d, bad = scan_plane_docs(scan_dir(root, sid))
        if bad:
            held.append(sid)
            skipped += [f"{sid}: plane {gid} cannot be read ({why}); none of {sid}'s circles are written and its "
                        "stickers in markers.json are kept as they are" for gid, why in sorted(bad.items())]
        scan_rows = _rows_of(sid, d, select, centre_warning_mm)
        if sid in held:
            for r in scan_rows:
                if r.used:
                    r.used = False
                    r.warnings.append(f"not exported: a plane of {sid} cannot be read (its stickers in markers.json "
                                      "are kept as they are)")
        else:
            circles += circles_from_docs(d, sid, select=lambda c: _exported(c, select))
        rows += scan_rows
    if existing is _READ_EXISTING_MARKERS:
        existing = load_markers(root)
    replaced = [sid for sid in scan_ids if sid not in held]
    merged = merge_stickers(circles, existing, sigma_mm=sigma_mm, scans=replaced,
                            restored_observations=restored_observations)
    merged.replaced_scans = frozenset(replaced)
    if manual is not None:
        stickers = [o for o in merged.markers.observations if o.kind == STICKER_CLASS]
        merged.markers = MarkerSet(list(manual) + stickers, sigma_mm=merged.markers.sigma_mm)
    merged.pair_changes = _changed_pair_notices(root, merged, matches)
    _summarize_exports(rows, merged, held, skipped)
    return rows, merged


def _changed_pair_notices(root, merged, matches):
    """List displaced sticker names and the saved matches that refer to them."""
    changes = {(scan, old): new for scan, old, new in merged.changed_slots}
    if not merged.displaced_names:
        return ()
    try:
        if matches is _READ_MATCHES:
            matches = load_matches(root)
    except (OSError, ValueError):
        return ("Saved photogrammetry pairs could not be checked against the changed sticker names.",)
    photos = {}
    for pair in matches.pairs if matches is not None else ():
        photos.setdefault(pair.marker, []).append(pair.photo)
    used = {row.marker for row in merged.markers.used() if row.kind == STICKER_CLASS}
    notices = []
    for scan, old in merged.displaced_names:
        name_change = changes.get((scan, old))
        targets = photos.get(old)
        if name_change is None and not targets:
            continue
        change = f"{scan}: {old} → {name_change}" if name_change is not None else f"{scan}: {old} loses its previous circle"
        if targets:
            points = ", ".join(sorted(set(targets)))
            effect = "Check the saved pair" if old in used else "The saved pair loses its used sticker"
            change += f" · {effect}: {points} ↔ {old}"
        notices.append(change)
    return tuple(notices)


def unexported_stickers(root: Path, scans) -> list[dict]:
    """List selected circles missing from the export and the reason for each."""
    scan_ids = [scan.id for scan in scans.enabled() if (scan_dir(root, scan.id) / "planes").is_dir()]
    if not scan_ids:
        return []
    rows, _ = sticker_table(root, scan_ids)
    circles = {}
    for scan in scan_ids:
        documents, _ = scan_plane_docs(scan_dir(root, scan))
        for document in documents:
            for circle in (document.get("fit") or {}).get("circles") or ():
                label = f"{document.get('name')}/cir{circle.get('circle_index', 0)}"
                circles[(scan, label)] = circle
    return [_unexported_row(row, circles.get((row.scan, row.source), {}))
            for row in rows if row.selected and not row.used]


def _unexported_row(row, circle):
    rim_failures = (circle.get("rim_refit") or {}, circle.get("rim_finish") or {})
    failed = next((fit for fit in rim_failures if fit.get("failed")), {})
    return {"scan": row.scan, "circle": row.source, "name": row.name,
            "reason": next((warning for warning in row.warnings if "not exported" in warning), "not exported"),
            "moved_mm": failed.get("moved_mm"),
            "fix": ("fit it by hand (Fit marker on a rim selection)" if failed
                    else "fitting cannot fix it (no marker point)")}


def _summarize_exports(rows, merged, held, skipped):
    """Attach warnings and the exported name and scan count to the preview."""
    merged.warnings[:0] = skipped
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
        if r.used and (observation := merged.by_circle.get(r.circle_key)) is not None:
            r.export_name = observation.marker
            r.n_scans = seen.get(r.export_name, 0)


@dataclass
class MarkerPanelRow:
    """One row of the Markers panel: a sticker circle of a scan, or an
    observation of another class (cones, …) from markers.json."""

    kind: str  # the class: "sticker", "cone", …
    scan: str
    name: str
    xyz: tuple[float, float, float] | None  # None: a sticker without its marker point
    use: bool  # stickers: exported and not set unused; others: markers.json "use"
    note: str
    n_scans: int  # scans whose used observations have this name
    sticker: StickerTableRow | None = None  # the circle, for stickers
    residual_mm: float | None = None  # 3-D, from the last adjustment (transforms.json)
    residual_normal_mm: float | None = None  # stickers: along the face normal
    residual_tangent_mm: float | None = None  # stickers: in the face


def build_sticker_panel_rows(rows: list[StickerTableRow], merged: StickerMerge, transforms: dict | None = None) -> list[MarkerPanelRow]:
    """The Markers panel's rows: ``rows`` / ``merged`` of :func:`sticker_table`
    (stickers as they would be exported, the other classes as markers.json
    has them) with the residuals of the adjustment ``transforms`` (the
    transforms.json document) where it has the observation."""
    obs = merged.markers.observations
    scans_of: dict[str, set[str]] = {}
    for o in obs:
        if o.use:
            scans_of.setdefault(o.marker, set()).add(o.scan)
    residual, by_circle = _observation_residuals(transforms or {}, merged)

    def with_residual(row: MarkerPanelRow, d) -> MarkerPanelRow:
        if d is not None:
            row.residual_mm = float(np.linalg.norm(d.get("residual_mm") or [0.0, 0.0, 0.0]))
            row.residual_normal_mm = d.get("residual_normal_mm")
            row.residual_tangent_mm = d.get("residual_tangent_mm")
        return row

    out = []
    for r in rows:
        o = merged.by_circle.get(r.circle_key) if r.used else None
        out.append(with_residual(MarkerPanelRow(
            kind=STICKER_CLASS, scan=r.scan, name=r.export_name or r.name or "", xyz=None if r.center is None else tuple(r.center),
            use=o is not None and o.use, note="" if o is None else o.note,
            n_scans=len(scans_of.get(r.export_name, ())) if r.used else 0, sticker=r,
        ), by_circle.get(r.circle_key) if o is not None else None))
    for o in obs:
        if o.kind != STICKER_CLASS:
            out.append(with_residual(MarkerPanelRow(
                kind=o.kind, scan=o.scan, name=o.marker, xyz=tuple(o.xyz), use=o.use, note=o.note,
                n_scans=len(scans_of.get(o.marker, ())),
            ), residual.get((o.scan, o.marker, o.kind))))
    return out


def _observation_residuals(document, merged):
    named, circles = {}, {}
    candidates = defaultdict(list)
    for observation in merged.by_circle.values():
        candidates[observation.scan, observation.marker].append(observation)
    for row in document.get("observations") or ():
        scan, marker, kind = (row.get(key) for key in ("scan", "marker", "kind"))
        if kind != STICKER_CLASS:
            named[scan, marker, kind] = row
            continue
        key = circle_key(scan, row.get("plane_id"), row.get("circle_index"))
        if key is not None:
            options = (merged.by_circle[key],) if key in merged.by_circle else ()
        else:
            options = candidates[scan, marker]
        observed = [obs for obs in options if _is_residual_of_point(document, row, obs)]
        if len(observed) == 1:
            circles[observed[0].circle_key] = row
    return named, circles


def _is_residual_of_point(document, row, observation):
    transform = (document.get("transforms") or {}).get(observation.scan)
    estimated = (document.get("markers") or {}).get(row.get("marker"))
    difference = row.get("residual_mm")
    if transform is None or estimated is None or difference is None:
        return True  # Some previous results identify only the unique name.
    measured = transform_point(np.asarray(transform), observation.xyz)
    target = np.asarray(estimated) + np.asarray(difference)
    return np.max(np.abs(measured - target)) <= RESIDUAL_COORDINATE_TOLERANCE_MM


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
