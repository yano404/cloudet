"""List the Mark circles and the sticker observations they produce."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.data.marker_types import CircleReference, Observation, circle_key, marker_point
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
class StickerTableRow(CircleReference):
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


def _circles_of(docs: list[dict]):
    """Read each circle together with its plane identity and display label."""
    for document in docs:
        plane_id = document.get("plane_id")
        name = str(document.get("name", f"p{plane_id}"))
        for circle in (document.get("fit") or {}).get("circles") or []:
            index = int(circle.get("circle_index", 0))
            yield plane_id, index, f"{name}/cir{index}", circle


def _exported(c: dict, select) -> bool:
    """Exported: selected (Φ, status), its rim-fit finish not failed and with a marker point."""
    finished = not (c.get("rim_finish") or {}).get("failed")
    return bool(select(c)) and finished and marker_point(c) is not None


def _rows_of(scan: str, docs: list[dict], select, centre_warning_mm: float) -> list[StickerTableRow]:
    rows = []
    for plane_id, circle_index, source, circle in _circles_of(docs):
        if not is_marker_circle(circle):  # other circles of the scan are not markers
            continue
        quality = circle.get("feature_quality") if isinstance(circle.get("feature_quality"), dict) else {}
        name = circle.get("name")
        top = marker_point(circle)
        finish_failed = (circle.get("rim_finish") or {}).get("failed")
        rows.append(StickerTableRow(
            scan=scan,
            source=source,
            name=name.strip() if isinstance(name, str) and name.strip() else None,
            name_auto=bool(circle.get("name_auto")),
            center=top,
            diameter_mm=float(circle.get("diameter_mm", 0.0)),
            height_mm=quality.get("feature_height_mm", circle.get("normal_offset_mm")),
            sigma_mm=quality.get("center_sigma_mm", circle.get("center_sigma_mm")),
            mismatch=quality.get("mismatch"),
            status=str(circle.get("status") or ""),
            dot_height_mm=(circle.get("dot") or {}).get("height_mm"),
            dot_n=(circle.get("dot") or {}).get("n_dot"),
            warnings=(
                list(quality.get("warnings") or []) + dot_warnings(circle)
                + rim_check_warnings(circle, centre_warning_mm=centre_warning_mm)
                + ([RIM_FINISH_FAILED_WARNING.format(why=finish_failed)] if finish_failed else [])
            ),
            used=_exported(circle, select),
            selected=bool(select(circle)),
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
    apply_sigma: bool = False,
    restore_observations: Callable[[MarkerSet | None, frozenset[str]], MarkerSet | None] | None = None,
    settings=None,
    matches=_READ_MATCHES,
) -> tuple[list[StickerTableRow], StickerMerge]:
    """Circles of all scans, and the markers :func:`export_markers` would write.

    A scan with an unreadable plane keeps all its previously exported stickers.
    Restore saved observations only for the scans being replaced.
    Supply ``docs`` and ``unreadable`` to preview unsaved planes, and ``manual``
    to preview unsaved reference points.
    """
    select = select_features(diameter_mm, include_warned=include_warned)
    docs = dict(docs or {})
    rows: list[StickerTableRow] = []
    circles = []
    skipped: list[str] = []
    retained_scans: list[str] = []  # Keep the published stickers if any plane of the scan cannot be read.
    centre_warning_mm = (settings or load_settings(root)).markers.centre_warning_mm
    for scan_id in scan_ids:
        if scan_id in docs:
            documents, unreadable_planes = docs[scan_id], dict((unreadable or {}).get(scan_id) or {})
        else:
            documents, unreadable_planes = scan_plane_docs(scan_dir(root, scan_id))
        if unreadable_planes:
            retained_scans.append(scan_id)
            skipped += [
                f"{scan_id}: plane {plane_id} cannot be read ({reason}); none of {scan_id}'s circles are written and its "
                "stickers in markers.json are kept as they are"
                for plane_id, reason in sorted(unreadable_planes.items())
            ]
        scan_rows = _rows_of(scan_id, documents, select, centre_warning_mm)
        if scan_id in retained_scans:
            for row in scan_rows:
                if row.used:
                    row.used = False
                    row.warnings.append(f"not exported: a plane of {scan_id} cannot be read (its stickers in markers.json "
                                      "are kept as they are)")
        else:
            circles += circles_from_docs(documents, scan_id, select=lambda circle: _exported(circle, select))
        rows += scan_rows
    if existing is _READ_EXISTING_MARKERS:
        existing = load_markers(root)
    replaced_scans = frozenset(scan_id for scan_id in scan_ids if scan_id not in retained_scans)
    if restore_observations is not None:
        existing = restore_observations(existing, replaced_scans)
    merged = merge_stickers(circles, existing, sigma_mm=sigma_mm, scans=replaced_scans, apply_sigma=apply_sigma)
    merged.replaced_scans = replaced_scans
    if manual is not None:
        stickers = [observation for observation in merged.markers.observations if observation.kind == STICKER_CLASS]
        merged.markers = replace(merged.markers, observations=list(manual) + stickers)
    merged.pair_changes = _changed_pair_notices(root, merged, matches)
    _summarize_exports(rows, merged, retained_scans, skipped)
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
    dropped = [f"{row.scan} {row.source}" + (f" {row.name}" if row.name else "")
               + f" ({next((warning for warning in row.warnings if 'not exported' in warning), 'no marker point')})"
               for row in rows if row.selected and not row.used and row.scan not in held]
    if dropped:
        merged.warnings.append(
            f"{len(dropped)} selected circle(s) are not exported (an earlier export of them is "
            "removed): " + "; ".join(dropped)
        )
    warned = [f"{row.scan} {row.source}" + (f" {row.name}" if row.name else "")
              + " (" + "; ".join(row.warnings) + ")"
              for row in rows if row.used and row.warnings]
    if warned:  # each row's Status gives its warnings: a note
        merged.notes.append(f"{len(warned)} circle(s) exported with warnings: " + "; ".join(warned))
    scan_counts = {row["name"]: len(row["scans"]) for row in merged.rows}
    for row in rows:
        if row.used and (observation := merged.by_circle.get(row.circle_key)) is not None:
            row.export_name = observation.marker
            row.n_scans = scan_counts.get(row.export_name, 0)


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


def build_sticker_panel_rows(
    rows: list[StickerTableRow], merged: StickerMerge, transforms: dict | None = None,
) -> list[MarkerPanelRow]:
    """The Markers panel's rows: ``rows`` / ``merged`` of :func:`sticker_table`
    (stickers as they would be exported, the other classes as markers.json
    has them) with the residuals of the adjustment ``transforms`` (the
    transforms.json document) where it has the observation."""
    observations = merged.markers.observations
    scans_of: dict[str, set[str]] = {}
    for observation in observations:
        if observation.use:
            scans_of.setdefault(observation.marker, set()).add(observation.scan)
    by_reading, by_name, by_circle = _observation_residuals(transforms or {}, merged)
    name_counts = Counter((obs.scan, obs.marker, obs.kind) for obs in observations)

    def with_residual(row: MarkerPanelRow, residual) -> MarkerPanelRow:
        if residual is not None:
            row.residual_mm = float(np.linalg.norm(residual.get("residual_mm") or [0.0, 0.0, 0.0]))
            row.residual_normal_mm = residual.get("residual_normal_mm")
            row.residual_tangent_mm = residual.get("residual_tangent_mm")
        return row

    panel_rows = []
    for sticker in rows:
        observation = merged.by_circle.get(sticker.circle_key) if sticker.used else None
        panel_rows.append(with_residual(MarkerPanelRow(
            kind=STICKER_CLASS, scan=sticker.scan, name=sticker.export_name or sticker.name or "",
            xyz=None if sticker.center is None else tuple(sticker.center),
            use=observation is not None and observation.use, note="" if observation is None else observation.note,
            n_scans=len(scans_of.get(sticker.export_name, ())) if sticker.used else 0, sticker=sticker,
        ), by_circle.get(sticker.circle_key) if observation is not None else None))
    for observation in observations:
        if observation.kind != STICKER_CLASS:
            name = (observation.scan, observation.marker, observation.kind)
            residuals = by_reading.get(observation.reading_id, ())
            if not residuals and name_counts[name] == 1:
                old_rows = by_name.get(name, ())
                if len(old_rows) == 1 and not old_rows[0].get("reading_id"):
                    residuals = old_rows
            residual = residuals[0] if observation.use and len(residuals) == 1 else None
            panel_rows.append(with_residual(MarkerPanelRow(
                kind=observation.kind, scan=observation.scan, name=observation.marker,
                xyz=tuple(observation.xyz), use=observation.use, note=observation.note,
                n_scans=len(scans_of.get(observation.marker, ())),
            ), residual))
    return panel_rows


def _observation_residuals(document, merged):
    by_reading, by_name, by_circle = defaultdict(list), defaultdict(list), {}
    candidates = defaultdict(list)
    for observation in merged.by_circle.values():
        candidates[observation.scan, observation.marker].append(observation)
    for row in document.get("observations") or ():
        scan, marker, kind = (row.get(key) for key in ("scan", "marker", "kind"))
        if kind != STICKER_CLASS:
            if reading_id := row.get("reading_id"):
                by_reading[reading_id].append(row)
            by_name[scan, marker, kind].append(row)
            continue
        key = circle_key(scan, row.get("plane_id"), row.get("circle_index"))
        if key is not None:
            options = (merged.by_circle[key],) if key in merged.by_circle else ()
        else:
            options = candidates[scan, marker]
        observed = [observation for observation in options if _is_residual_of_point(document, row, observation)]
        if len(observed) == 1:
            by_circle[observed[0].circle_key] = row
    return by_reading, by_name, by_circle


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
