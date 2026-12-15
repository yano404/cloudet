"""The project's reference points (cones) as Register's Reference points tab edits them: one set of data whichever
way it is entered.

The adjustment reads the cones from ``registration/markers.json`` (its observations that are not stickers), and
Mark's Enter markers… writes them there. So the observations are taken from markers.json, always; what markers.json
cannot hold is kept in ``objects/references.json`` beside it: each point's world position (used as ``none`` for
now), an observation's covariance as given, where each row came from, and the hand edits (when, the value before).
An observation of references.json that no longer matches markers.json's (changed in Mark after) is not used, and
said.

Saving uses one recoverable update for the observations and reference details.
The adjustment reads the committed marker observations. A saved covariance
that markers.json cannot hold is refused.

The table's rows are checked as a file's are (:func:`cloudet.data.reference_tables.import_table`: an ID twice in a
scan, an unknown scan, a value that is not a number, no σ), and an ID tied to nothing: an observation whose ID no
other scan observes (no other probe value, no sticker of that name) and that has no world position links no scans.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from cloudet.data import markers as marker_records
from cloudet.data.device_positions import cone_update_paths
from cloudet.data.files import capture_reads, content_digest, file_digest_if_readable, project_reader, project_writer
from cloudet.data.reference_tables import RowCheck, check_reference_rows, reference_columns
from cloudet.data.table_input import named_cells, text_table_rows
from cloudet.data.marker_checks import check_manual_markers
from cloudet.data.markers import ChangedMeanwhile, MarkerSet, Observation, load_markers, manual_digest
from cloudet.data.records import edit_entry
from cloudet.register.polyworks_cones import merge_polyworks_cones
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.references import (
    RefObservation,
    RefPoint,
    References,
    load_references,
    reference_reading_payload,
    references_path,
    save_references,
)

__all__ = ["OBS_COLUMNS", "ReferenceState", "WORLD_COLUMNS", "apply_cone_rows", "validate_cone_rows", "edit_note", "import_world",
           "load_reference_points", "reference_observation_rows", "parse_rows", "save_reference_points", "point_sigma_text",
           "world_rows"]

OBS_COLUMNS = ("scan", "id", "x", "y", "z", "sigma", "use", "class", "note")
WORLD_COLUMNS = ("id", "x", "y", "z", "sx", "sy", "sz", "use")
_SAME_MM = 1e-9
STICKER = "sticker"


@dataclass(frozen=True)
class ReferenceVersion:
    """Versions of the editable cone observations and their reference details."""

    markers: str
    references: str | None


@dataclass
class ReferenceState:
    references: References
    notes: list = field(default_factory=list)  # what did not fit between markers.json and references.json
    default_sigma_mm: float | None = None  # markers.json's sigma_mm (an observation without its own σ takes it)
    sticker_names: frozenset = frozenset()  # names of the stickers in markers.json (an ID among them is tied)
    based_on: ReferenceVersion | None = None


@dataclass(frozen=True)
class ProbeEdit:
    """One confirmed insertion, replacement or removal of a probe reading."""

    previous_marker: str
    previous: RefObservation | None
    previous_point_index: int | None
    previous_index: int | None
    marker: str
    reading: RefObservation | None


def _cov_of_sigma(sigma_mm):
    return None if sigma_mm is None else np.eye(3) * float(sigma_mm) ** 2


def load_reference_points(root: str | Path) -> ReferenceState:
    """The reference points: markers.json's hand-entered observations, with references.json's world positions,
    covariances, sources and edits where they still match."""
    with project_reader(root):
        return reference_points_from_markers(root, load_markers(root))


def reference_points_from_markers(root, ms) -> ReferenceState:
    """Read the saved reference details for an already loaded marker table."""
    return read_reference_snapshot(root, ms)[1]


def read_reference_snapshot(root, markers, *, scans=None):
    """Read the saved reference details and the editable view of the same version."""
    with capture_reads() as reads:
        saved = load_references(root, scans=scans)
    contents = reads.get(references_path(root).resolve())
    digest = content_digest(contents) if contents is not None else None
    return saved, reference_state_from_records(markers, saved, digest)


def reference_state_from_records(ms, saved, digest=None):
    """Reconcile editable reference details with the observations that were published."""
    manual = [o for o in ms.observations if o.kind != STICKER] if ms is not None else []
    stickers = frozenset(o.marker for o in (ms.observations if ms else ()) if o.kind == STICKER)
    version = ReferenceVersion(manual_digest(manual), digest)
    extras = defaultdict(list)
    for p in saved.points if saved else ():
        for reading in p.observations:
            extras[(reading.scan, p.name)].append(reading)
    refs = References(edits=list(saved.edits) if saved else [])
    notes = [saved.read_notice] if saved and saved.read_notice else []
    by_name: dict[str, RefPoint] = {}

    def point(name):
        if name not in by_name:
            by_name[name] = RefPoint(name)
            refs.points.append(by_name[name])
        return by_name[name]

    for marker in manual:
        extra_rows = extras.get((marker.scan, marker.marker), [])
        ex = _take_reference_detail(extra_rows, marker)
        if ex is not None and _same_marker_reading(ex, marker):
            obs = replace(ex, note=marker.note, position=marker.position, position_id=marker.position_id,
                          source=marker.source or ex.source, reading_id=marker.reading_id)
        else:
            if ex is not None:
                notes.append(f"{marker.marker} in {marker.scan}: changed in markers.json after references.json was saved "
                             "taken from markers.json")
            obs = RefObservation(marker.scan, marker.xyz, _cov_of_sigma(marker.sigma_mm), marker.use, marker.note,
                                 marker.source or "markers.json", marker.kind, marker.position, marker.position_id, marker.reading_id)
        point(marker.marker).observations.append(obs)
    for (scan, name), remaining in sorted(extras.items()):
        if remaining:
            notes.append(f"{name} in {scan}: in references.json but not in markers.json left out")
    for p in saved.points if saved else ():
        if p.world is not None:
            point(p.name).world = p.world
    return ReferenceState(refs, notes, None if ms is None else ms.sigma_mm, stickers, based_on=version)



def _same_marker_reading(detail, marker):
    return (np.allclose(detail.xyz, marker.xyz, rtol=0, atol=_SAME_MM) and detail.use == marker.use
            and detail.kind == marker.kind and _sigma_of(detail.covariance, strict=False) == marker.sigma_mm)


def _take_reference_detail(details, marker):
    order = next((index for index, detail in enumerate(details) if detail.reading_id == marker.reading_id), None)
    if order is None:
        order = next((index for index, detail in enumerate(details)
                      if not detail.reading_id and _same_marker_reading(detail, marker)), None)
    if order is None and len(details) == 1:
        order = 0
    return None if order is None else details.pop(order)


def _reference_version(root, manual):
    return ReferenceVersion(manual_digest(manual), file_digest_if_readable(references_path(root)))


def _sigma_of(cov, *, strict: bool = True) -> float | None:
    """The one σ markers.json holds for a covariance: None when it is not given; ValueError (``strict``) or nan
    for one it cannot hold (0, different per axis, correlated)."""
    if cov is None:
        return None
    c = np.asarray(cov, float)
    s = float(np.sqrt(c[0, 0]))
    if s > 0 and np.allclose(c, np.eye(3) * c[0, 0], rtol=1e-9, atol=0):
        return s
    if strict:
        raise ValueError("σ 0 or a covariance other than σ²·I cannot be written to markers.json")
    return float("nan")


def point_sigma_text(cov) -> str:
    """A covariance as the table shows it: empty when not given (≠ "0")."""
    if cov is None:
        return ""
    d = np.sqrt(np.diag(np.asarray(cov, float)))
    return f"{d[0]:g}" if np.allclose(d, d[0]) else " / ".join(f"{v:g}" for v in d)


def _sigma_exact(cov) -> str:
    """σ as the row's text: exact (it reads back the same covariance); "" when not given; per axis when they
    differ (such a row is refused when saved: markers.json holds one σ)."""
    if cov is None:
        return ""
    c = np.diag(np.asarray(cov, float))

    def text(v):  # the shortest σ whose square is the covariance as stored
        return next((t for k in range(6, 18) if float(t := f"{np.sqrt(v):.{k}g}") ** 2 == v), repr(float(np.sqrt(v))))

    return text(c[0]) if c[0] == c[1] == c[2] else " / ".join(text(v) for v in c)


def reference_observation_rows(refs: References) -> list[dict]:
    """The probe values per scan as the table's text rows (with each row's source and its key in ``refs``)."""
    out = []
    for p in refs.points:
        for o in p.observations:
            # the values as they are (shortest text that reads back the same float): a row not edited is unchanged
            out.append({"scan": o.scan, "id": p.name, "x": repr(o.xyz[0]), "y": repr(o.xyz[1]),
                        "z": repr(o.xyz[2]), "sigma": _sigma_exact(o.covariance), "use": "true" if o.use else "false",
                        "class": o.kind, "note": o.note, "source": o.source, "reading_id": o.reading_id})
    return out


def world_rows(refs: References) -> list[dict]:
    """Format the world positions as table rows."""
    out = []
    for p in refs.points:
        if p.world is None:
            continue
        w = p.world
        s = ["", "", ""] if w.covariance is None else [f"{v:g}" for v in np.sqrt(np.diag(w.covariance))]
        out.append({"id": p.name, "x": f"{w.xyz[0]:.4f}", "y": f"{w.xyz[1]:.4f}", "z": f"{w.xyz[2]:.4f}",
                    "sx": s[0], "sy": s[1], "sz": s[2], "use": w.use})
    return out


def parse_rows(text: str, *, source: str = "pasted") -> tuple[list[dict], bool]:
    """Rows pasted or read from a file (comma or tab separated) as the table's text rows, and whether they are
    probe values per scan (a scan column; else world positions). With a header its columns are found by name
    (as :func:`import_table` reads them); without, they are taken in the table's order (scan, id, x, y, z, σ, use,
    class, note). Nothing is checked here (:func:`validate_cone_rows`). ``source``: each row's source (``file`` makes
    ``file:<line>``)."""
    table = text_table_rows(text, separators=("\t", ","), skip_empty=False)
    table = [row for row in table if row and (len(row) > 1 or row[0].strip())]
    if not table:
        return [], True
    columns = reference_columns(table[0])
    header = "x" in columns and "y" in columns
    if header:
        body, first = table[1:], 2
        per_scan = "scan" in columns
    else:
        body, first, per_scan = table, 1, True
        columns = {key: i for i, key in enumerate(OBS_COLUMNS)}
    out = []
    for line, raw in enumerate(body, start=first):
        cells = named_cells(raw, columns)
        cell = lambda key: cells.get(key, "")
        row = {key: cell(key) for key in OBS_COLUMNS}
        row.update(use=cell("use") or "true", source=f"{source}:{line}" if source != "pasted" else "pasted")
        row["class"] = cell("class") or "cone"
        if not per_scan:
            row.update(sx=cell("sx") or cell("sigma"), sy=cell("sy") or cell("sigma"), sz=cell("sz") or cell("sigma"))
        elif not row["sigma"] and any(cell(k) for k in ("sx", "sy", "sz")):
            # σ per axis in a file of probe values: one σ when they agree; else kept as written ("a / b / c"),
            # which the row's check refuses when read (markers.json holds one σ per observation)
            axes = [cell(k) for k in ("sx", "sy", "sz")]
            row["sigma"] = axes[0] if len(set(axes)) == 1 else " / ".join(axes)
        out.append(row)
    return out, per_scan


def edit_note(refs: References, scan: str, name: str) -> str:
    """The last hand edit of one observation, as shown in the table's source column, or ""."""
    target = f"{name}@{scan}"
    e = next((e for e in reversed(refs.edits) if e.get("target") == target and e.get("op") == "set observation"),
             None)
    if e is None or e.get("before") is None:
        return ""
    xyz = e["before"].get("xyz") or []
    return f"{(e.get('at') or '')[5:10]} · was " + ", ".join(f"{v:.3f}" for v in xyz)


def validate_cone_rows(rows: list[dict], scans, *, world: References | None = None, sticker_names=frozenset(),
               also: References | None = None, default_sigma_mm: float | None = None) -> tuple[References, list[RowCheck]]:
    """The probe-value rows as observations, and every row's checks (``RowCheck.row``: the row's index in
    ``rows``; a row with an error is not taken). ``world``: the points' world positions (a point with one is
    tied); ``sticker_names``: names a sticker carries (an ID among them is tied); ``also``: observations kept
    beside the rows (an import's: the project's others), which tie them too. ``default_sigma_mm``: markers.json's
    σ for an observation without one (:func:`import_table`: a row without σ is then told, not a notice; one with σ
    per axis is an error on that row)."""
    if not rows:
        return References(), []
    refs, checks = check_reference_rows(rows, per_scan=True, scans=scans, source="table",
                                       default_sigma_mm=default_sigma_mm, marker_storage=True)
    bad = {check.row for check in checks if check.level == "error"}
    # tied: another scan observes the ID (a probe value or a sticker), or it has a world position
    taken = [(i, r) for i, r in enumerate(rows) if i not in bad]
    scans_of: dict[str, set] = {}
    for p in also.points if also is not None else ():
        scans_of.setdefault(p.name, set()).update(o.scan for o in p.observations)
    for _i, r in taken:
        scans_of.setdefault(r["id"].strip(), set()).add(r["scan"].strip())
    has_world = {p.name for p in (world.points if world else ()) if p.world is not None}
    for i, r in taken:
        name = r["id"].strip()
        if len(scans_of[name]) < 2 and name not in sticker_names and name not in has_world:
            checks.append(RowCheck(i, "notice", f"{name}: no other scan observes it and it has no world position "
                                                "(it ties nothing)"))
    return refs, sorted(checks, key=lambda c: (c.row, c.level != "error"))


def apply_cone_rows(base: References, rows: list[dict], parsed: References, *, at: str | None = None,
                    remove_missing: bool = True, probe_edits=None) -> References:
    """Apply all the validated probe values, retaining each saved reading's own ID."""
    desired = [(point.name, reading) for point in parsed.points for reading in point.observations]
    if len(desired) != len(rows):
        raise ValueError("Rows that did not pass the checks cannot be saved.")
    return _apply_probe_readings(base, desired, remove_missing=remove_missing, at=at, probe_edits=probe_edits)


def _apply_probe_readings(base, desired, *, remove_missing, at=None, probe_edits=None):
    previous = {(point.name, index): reading for point in base.points for index, reading in enumerate(point.observations)}
    memberships = defaultdict(list)
    identities = {}
    for location, reading in previous.items():
        memberships[(location[0], reading.scan)].append(location)
        if reading.reading_id:
            identities[reading.reading_id] = location

    revised = defaultdict(list)
    point_indices = {point.name: index for index, point in enumerate(base.points)}
    edits, assigned = list(base.edits), set()
    requested = Counter((name, reading.scan) for name, reading in desired)
    reserved = {reading.reading_id for _, reading in desired if reading.reading_id}
    for name, reading in desired:
        group = (name, reading.scan)
        candidates = [(location, previous[location]) for location in memberships[group]
                      if location not in assigned and previous[location].reading_id not in reserved]
        replaces_single = not remove_missing and requested[group] == len(memberships[group]) == 1
        location = _find_previous_reading(reading, identities, candidates, replace_single=replaces_single)
        before = previous.get(location)
        updated = _edit_probe_reading(name, reading, location, before, edits, at)
        if probe_edits is not None and before is not updated:
            previous_name, previous_index = location if location is not None else (name, None)
            probe_edits.append(ProbeEdit(previous_name, before, point_indices.get(previous_name),
                                         previous_index, name, updated))
        if location is not None:
            assigned.add(location)
        revised[name].append(updated)

    for location, reading in previous.items():
        name = location[0]
        if location in assigned:
            continue
        if remove_missing:
            edits.append(edit_entry("remove observation", f"{name}@{reading.scan}",
                                    reference_reading_payload(reading), None, at))
            if probe_edits is not None:
                probe_edits.append(ProbeEdit(name, reading, point_indices[name], location[1], name, None))
        else:
            revised[name].append(reading)
    worlds = {point.name: point.world for point in base.points}
    names = dict.fromkeys((*worlds, *revised))
    return References([RefPoint(name, worlds.get(name), revised[name])
                       for name in names if revised[name] or worlds.get(name) is not None], edits)


def _find_previous_reading(reading, identities, candidates, *, replace_single):
    if reading.reading_id:
        return identities.get(reading.reading_id)
    sources = [location for location, prior in candidates if prior.source and prior.source == reading.source]
    if len(sources) == 1:
        return sources[0]
    same = [location for location, prior in candidates
            if prior.kind == reading.kind and np.allclose(prior.xyz, reading.xyz, rtol=0, atol=_SAME_MM)]
    if len(same) == 1:
        return same[0]
    return candidates[0][0] if replace_single and len(candidates) == 1 else None


def _edit_probe_reading(name, reading, location, before, edits, at):
    explicit_position = bool(reading.position_key)
    unchanged_position = not explicit_position or (
        before is not None and before.position_key == reading.position_key and before.source == reading.source)
    if before is not None and location[0] == name and before.scan == reading.scan and _same(before, reading) and unchanged_position:
        return before
    keeping_position = before is not None and before.scan == reading.scan and reading.kind == "cone"
    if keeping_position and not explicit_position:
        reading = replace(reading, position=before.position, position_id=before.position_id)
    identity = before.reading_id if before is not None and before.reading_id else reading.reading_id
    after = replace(reading, reading_id=identity or uuid4().hex)
    edits.append(edit_entry("set observation", f"{name}@{after.scan}", None if before is None else
                            reference_reading_payload(before), reference_reading_payload(after), at))
    return after


def _same(a: RefObservation, b: RefObservation) -> bool:
    ca, cb = a.covariance, b.covariance
    cov = (ca is None and cb is None) or (ca is not None and cb is not None and np.allclose(ca, cb, rtol=1e-9, atol=0))
    return (np.allclose(a.xyz, b.xyz, rtol=0, atol=_SAME_MM) and cov and a.use == b.use and a.note == b.note
            and a.kind == b.kind)


def import_world(refs: References, parsed: References, *, at: str | None = None) -> References:
    """``refs`` with the world positions of a table without a scan column (used as ``none``: each point's world
    position is set, the value before kept)."""
    out = References([RefPoint(p.name, p.world, list(p.observations)) for p in refs.points], list(refs.edits))
    for p in parsed.points:
        if p.world is None:
            continue
        try:
            out.point(p.name)
        except KeyError:
            out.points.append(RefPoint(p.name))
        out.set_world(p.name, p.world.xyz, covariance=p.world.covariance, use=p.world.use, at=at)
    return out


def apply_polyworks_cones(base: References, imported, scans, *, probe_edits=None) -> References:
    """Update the reference table and its edit history from a position-based import."""
    existing = [Observation(row.scan, point.name, row.xyz, use=row.use, sigma_mm=_sigma_of(row.covariance),
                            note=row.note, kind=row.kind, position=row.position, position_id=row.position_id,
                            source=row.source, reading_id=row.reading_id)
                for point in base.points for row in point.observations]
    merged = merge_polyworks_cones(existing, imported, scans)
    desired = [(row.marker, RefObservation(row.scan, row.xyz, _cov_of_sigma(row.sigma_mm), row.use, row.note,
                                          row.source, row.kind, row.position, row.position_id, row.reading_id))
               for row in merged]
    return _apply_probe_readings(base, desired, remove_missing=True, probe_edits=probe_edits)


def _manual_markers(root, references):
    observations, errors = [], []
    for point in references.points:
        for row in point.observations:
            try:
                sigma = _sigma_of(row.covariance)
            except ValueError as error:
                errors.append(f"{point.name} in {row.scan}: {error}")
                continue
            source = row.source if row.position_key or (row.source and " (" in row.source) else ""
            observations.append(Observation(
                row.scan, point.name, tuple(row.xyz), use=row.use, sigma_mm=sigma,
                note=row.note, kind=row.kind, position=row.position, position_id=row.position_id, source=source,
                reading_id=row.reading_id,
            ))
    invalid, _ = check_manual_markers(root, observations)
    if errors or invalid:
        raise ValueError("reference points not saved: " + "; ".join([*errors, *invalid]))
    return observations


def save_reference_points(root: str | Path, refs: References, *,
                          based_on: ReferenceVersion | None = None, operation=None) -> tuple[Path, Path]:
    """Save cones and reference details together, preserving exported stickers."""
    with project_writer(root):
        recover_project_update(root)
        manual = _manual_markers(root, refs)
        saved = load_markers(root) or MarkerSet()
        stickers = [row for row in saved.observations if row.kind == STICKER]
        current = _reference_version(root, [row for row in saved.observations if row.kind != STICKER])
        if based_on is not None and current.markers != based_on.markers:
            raise ChangedMeanwhile("markers.json's cones changed since the reference points were read (saved from "
                                   "another window?): nothing was written; read them again and make the change again")
        if based_on is not None and current.references != based_on.references:
            raise ChangedMeanwhile("references.json changed since the reference points were read; "
                                   "nothing was written; read them again and make the change again")
        targets = cone_update_paths(root)
        update = (project_update(root, targets) if operation is None else
                  publish_project_actions(root, (operation,), targets))
        with update:
            references = save_references(root, refs)
            stored = MarkerSet(manual + stickers, sigma_mm=saved.sigma_mm, retired_stickers=saved.retired_stickers)
            marker_file = marker_records.save_markers(root, stored)
    return marker_file, references
