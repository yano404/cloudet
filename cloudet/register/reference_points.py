"""The project's reference points (cones) as Register's Reference points tab edits them: one set of data whichever
way it is entered.

The adjustment reads the cones from ``registration/markers.json`` (its observations that are not stickers), and
Mark's Enter markers… writes them there. So the observations are taken from markers.json, always; what markers.json
cannot hold is kept in ``objects/references.json`` beside it: each point's world position (used as ``none`` for
now), an observation's covariance as given, where each row came from, and the hand edits (when, the value before).
An observation of references.json that no longer matches markers.json's (changed in Mark after) is not used, and
said.

Saving (:func:`save_reference_points`) writes both with one commit point: references.json first, recording the
digest of the hand-entered observations markers.json has before and the one it is about to be written with, then
markers.json (its stickers as they are, the hand-entered observations replaced: what Enter markers… writes).
Reading compares markers.json's digest with that record: the new one, the save is complete; the old one, the
save stopped between the two files (the values being saved are shown, said, and Save writes them again);
neither, markers.json was changed after (in Mark): each observation is matched by value. So a save that fails
half way never loses the hand edits nor passes them off as Mark's. markers.json holds one σ per observation (> 0)
or none: a covariance it cannot hold (σ 0, different per axis) is refused, never turned into "not given".

The table's rows are checked as a file's are (:func:`cloudet.data.references.import_table`: an ID twice in a
scan, an unknown scan, a value that is not a number, no σ), and an ID tied to nothing: an observation whose ID no
other scan observes (no other probe value, no sticker of that name) and that has no world position links no scans.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cloudet.data.files import project_writer
from cloudet.data.markers import ChangedMeanwhile, manual_digest
from cloudet.data.references import (
    RefObservation,
    RefPoint,
    References,
    RowCheck,
    import_table,
    load_references,
    reference_columns,
    save_references,
)

__all__ = ["OBS_COLUMNS", "ReferenceState", "WORLD_COLUMNS", "apply_rows", "check_rows", "edit_note", "import_world",
           "load_reference_points", "observation_rows", "parse_rows", "save_reference_points", "point_sigma_text",
           "world_rows"]

OBS_COLUMNS = ("scan", "id", "x", "y", "z", "sigma", "use", "class", "note")
WORLD_COLUMNS = ("id", "x", "y", "z", "sx", "sy", "sz", "use")
_SAME_MM = 1e-9
STICKER = "sticker"


@dataclass
class ReferenceState:
    references: References
    notes: list = field(default_factory=list)  # what did not fit between markers.json and references.json
    default_sigma_mm: float | None = None  # markers.json's sigma_mm (an observation without its own σ takes it)
    sticker_names: frozenset = frozenset()  # names of the stickers in markers.json (an ID among them is tied)
    unfinished: bool = False  # the last save stopped before markers.json was written: Save writes it again
    based_on: str = ""  # manual_digest of markers.json's hand-entered observations when read (save checks it)




def _cov_of_sigma(sigma_mm):
    return None if sigma_mm is None else np.eye(3) * float(sigma_mm) ** 2


def load_reference_points(root: str | Path) -> ReferenceState:
    """The reference points: markers.json's hand-entered observations, with references.json's world positions,
    covariances, sources and edits where they still match."""
    from cloudet.data.markers import load_markers

    return reference_points_from_markers(root, load_markers(root))


def reference_points_from_markers(root, ms) -> ReferenceState:
    """Read the saved reference details for an already loaded marker table."""
    manual = [o for o in ms.observations if o.kind != STICKER] if ms is not None else []
    saved = load_references(root)
    stickers = frozenset(o.marker for o in (ms.observations if ms else ()) if o.kind == STICKER)
    sync = (saved.sync or {}) if saved else {}
    now = manual_digest(manual)
    if sync and now != sync.get("after") and now == sync.get("before"):
        # the last save wrote references.json and stopped before markers.json: its values, said, saved again
        refs = References([RefPoint(p.name, p.world, list(p.observations)) for p in saved.points],
                          list(saved.edits))
        return ReferenceState(refs, ["the last save of the reference points stopped before markers.json was "
                                     "written: shown are the values being saved (markers.json, which the "
                                     "adjustment reads, still has the earlier ones). Save again to finish."],
                              None if ms is None else ms.sigma_mm, stickers, unfinished=True, based_on=now)
    extras = {(o.scan, p.name): o for p in (saved.points if saved else ()) for o in p.observations}
    refs = References(edits=list(saved.edits) if saved else [])
    notes = []
    by_name: dict[str, RefPoint] = {}

    def point(name):
        if name not in by_name:
            by_name[name] = RefPoint(name)
            refs.points.append(by_name[name])
        return by_name[name]

    for o in manual:
        ex = extras.pop((o.scan, o.marker), None)
        if ex is not None and np.allclose(ex.xyz, o.xyz, rtol=0, atol=_SAME_MM) and ex.use == o.use \
                and ex.kind == o.kind and _sigma_of(ex.covariance, strict=False) == o.sigma_mm:
            obs = replace(ex, note=o.note, position=o.position, position_id=o.position_id, source=o.source or ex.source)
        else:
            if ex is not None:
                notes.append(f"{o.marker} in {o.scan}: changed in markers.json after references.json was saved "
                             "taken from markers.json")
            obs = RefObservation(o.scan, o.xyz, _cov_of_sigma(o.sigma_mm), o.use, o.note,
                                 o.source or "markers.json", o.kind, o.position, o.position_id)
        point(o.marker).observations.append(obs)
    for (scan, name) in sorted(extras):
        notes.append(f"{name} in {scan}: in references.json but not in markers.json left out")
    for p in saved.points if saved else ():
        if p.world is not None:
            point(p.name).world = p.world
    return ReferenceState(refs, notes, None if ms is None else ms.sigma_mm, stickers, based_on=now)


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


def observation_rows(refs: References) -> list[dict]:
    """The probe values per scan as the table's text rows (with each row's source and its key in ``refs``)."""
    out = []
    for p in refs.points:
        for o in p.observations:
            # the values as they are (shortest text that reads back the same float): a row not edited is unchanged
            out.append({"scan": o.scan, "id": p.name, "x": repr(o.xyz[0]), "y": repr(o.xyz[1]),
                        "z": repr(o.xyz[2]), "sigma": _sigma_exact(o.covariance), "use": "true" if o.use else "false",
                        "class": o.kind, "note": o.note, "source": o.source, "key": (o.scan, p.name)})
    return out


def world_rows(refs: References) -> list[dict]:
    """The world positions as the table's text rows (none for now)."""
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
    class, note). Nothing is checked here (:func:`check_rows`). ``source``: each row's source (``file`` makes
    ``file:<line>``)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], True
    delim = "\t" if "\t" in lines[0] else ","
    table = list(csv.reader(lines, delimiter=delim))
    col = reference_columns(table[0])
    has_head = col["x"] is not None and col["y"] is not None
    if has_head:
        body, first = table[1:], 2
        per_scan = col["scan"] is not None
    else:
        body, first, per_scan = table, 1, True
        col = {k: (i if i < 9 else None) for i, k in enumerate(("scan", "name", "x", "y", "z", "sigma", "use",
                                                                   "class", "note"))}
    out = []
    for k, r in enumerate(body):
        def cell(key):
            i = col.get(key)
            return r[i].strip() if i is not None and i < len(r) else ""

        row = {"scan": cell("scan"), "id": cell("name"), "x": cell("x"), "y": cell("y"), "z": cell("z"),
               "sigma": cell("sigma"), "use": cell("use") or "true", "class": cell("class") or "cone",
               "note": cell("note"), "source": f"{source}:{first + k}" if source != "pasted" else "pasted"}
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
    """The last hand edit of one observation, as the table's source shows it ("typed 12-01 · was …"), or ""."""
    target = f"{name}@{scan}"
    e = next((e for e in reversed(refs.edits) if e.get("target") == target and e.get("op") == "set observation"),
             None)
    if e is None or e.get("before") is None:
        return ""
    xyz = e["before"].get("xyz") or []
    return f"{(e.get('at') or '')[5:10]} · was " + ", ".join(f"{v:.3f}" for v in xyz)


def _csv(rows: list[dict], columns) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["sigma" if c == "sigma" else c for c in columns])
    for r in rows:
        w.writerow([str(r.get(c, "")) for c in columns])
    return buf.getvalue()


def check_rows(rows: list[dict], scans, *, world: References | None = None, sticker_names=frozenset(),
               also: References | None = None, default_sigma_mm: float | None = None) -> tuple[References, list[RowCheck]]:
    """The probe-value rows as observations, and every row's checks (``RowCheck.row``: the row's index in
    ``rows``; a row with an error is not taken). ``world``: the points' world positions (a point with one is
    tied); ``sticker_names``: names a sticker carries (an ID among them is tied); ``also``: observations kept
    beside the rows (an import's: the project's others), which tie them too. ``default_sigma_mm``: markers.json's
    σ for an observation without one (:func:`import_table`: a row without σ is then told, not a notice; one with σ
    per axis is an error on that row)."""
    if not rows:
        return References(), []
    refs, checks = import_table(_csv(rows, OBS_COLUMNS), scans=scans, source="table",
                                default_sigma_mm=default_sigma_mm)
    checks = [RowCheck(c.row - 2, c.level, c.text) for c in checks]
    bad = {c.row for c in checks if c.level == "error"}
    for i, r in enumerate(rows):
        if i in bad:
            continue
        if r.get("class", "").strip().lower() == STICKER:
            checks.append(RowCheck(i, "error", f"{r['id']}: class 'sticker' comes from the fitted circles"))
            bad.add(i)
            continue
        sig = str(r.get("sigma", "")).strip()
        try:
            zero = sig != "" and float(sig) == 0.0
        except ValueError:
            zero = False
        if zero:
            checks.append(RowCheck(i, "error", f"{r['id']}: σ 0 cannot be written to markers.json (the adjustment "
                                                "needs σ > 0); leave it empty for 'not given'"))
            bad.add(i)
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


def apply_rows(base: References, rows: list[dict], parsed: References, *, at: str | None = None,
               remove_missing: bool = True) -> References:
    """``base`` changed to the checked rows ``parsed`` (:func:`check_rows`): every observation added, changed or
    removed is an edit (when, the value before); the source of a row added or changed is the row's own (the
    table marks a row edited by hand "typed"; a file's row keeps its file and line), an unchanged row keeps its
    own. World positions are kept.

    An observation is removed only when no row names it (the person deleted the row), and only with
    ``remove_missing`` (an import adds and replaces, never removes). A row that did not pass the checks (not in
    ``parsed``) is never read as removed: ValueError, nothing changed."""
    def key(r):
        return (str(r.get("scan", "")).strip(), str(r.get("id", "")).strip())

    now = {(o.scan, p.name): o for p in parsed.points for o in p.observations}
    named = {key(r) for r in rows}
    failed = sorted(named - now.keys())
    if failed:
        raise ValueError("rows that did not pass the checks cannot be saved: "
                         + ", ".join(f"{n} in {s or '?'}" for s, n in failed))
    out = References([RefPoint(p.name, p.world, list(p.observations)) for p in base.points], list(base.edits))
    src = {key(r): r.get("source") or "typed" for r in rows}
    old = {(o.scan, p.name): o for p in base.points for o in p.observations}
    for k in (old.keys() - named) if remove_missing else ():
        out.remove_observation(k[1], k[0], at=at)
    for k, o in now.items():
        b = old.get(k)
        if b is not None and _same(b, o):
            continue
        out.set_observation(k[1], k[0], o.xyz, covariance=o.covariance, use=o.use, note=o.note, kind=o.kind,
                            source=src.get(k, "typed"), position=b.position if b is not None and o.kind == "cone" else "",
                            position_id=b.position_id if b is not None and o.kind == "cone" else "",
                            at=at)
    return out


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


def apply_polyworks_cones(base: References, imported, scans) -> References:
    """Update the reference table and its edit history from a position-based import."""
    from cloudet.data.markers import Observation
    from cloudet.register.polyworks_cones import merge_polyworks_cones

    existing = [Observation(o.scan, p.name, o.xyz, use=o.use, sigma_mm=_sigma_of(o.covariance),
                            note=o.note, kind=o.kind, position=o.position, position_id=o.position_id, source=o.source)
                for p in base.points for o in p.observations]
    merged = merge_polyworks_cones(existing, imported, scans)
    by_key = {(o.scan, o.marker): o for o in existing}
    wanted = {(o.scan, o.marker): o for o in merged}
    if len(wanted) != len(merged):
        raise ValueError("PolyWorks import would give a scan two observations of the same cone")
    out = References([RefPoint(p.name, p.world, list(p.observations)) for p in base.points], list(base.edits))
    for scan, marker in by_key.keys() - wanted.keys():
        out.remove_observation(marker, scan)
    for key, o in wanted.items():
        if by_key.get(key) != o:
            out.set_observation(o.marker, o.scan, o.xyz, covariance=_cov_of_sigma(o.sigma_mm), use=o.use,
                                note=o.note, kind=o.kind, source=o.source, position=o.position, position_id=o.position_id)
    return out


def save_reference_points(root: str | Path, refs: References, *, based_on: str | None = None) -> tuple[Path, Path]:
    """Write the observations to markers.json (its stickers kept; what Enter markers… writes) and everything to
    references.json. Refused (ValueError, nothing written) for an observation markers.json cannot hold or one
    the markers' checks refuse (an unknown scan, a scan observing one marker twice). ``based_on``: the digest
    of markers.json's hand-entered observations the edited state was read from (:attr:`ReferenceState.based_on`);
    when given and markers.json holds others now (another window saved meanwhile), refused with
    :class:`ChangedMeanwhile`, nothing written: what that writer added is not dropped."""
    with project_writer(root):
        from cloudet.data.markers import MarkerSet, Observation, load_markers
        from cloudet.data.marker_checks import check_manual_markers
        from cloudet.data.markers import save_markers

        manual, problems = [], []
        for p in refs.points:
            for o in p.observations:
                try:
                    sigma = _sigma_of(o.covariance)
                except ValueError as e:
                    problems.append(f"{p.name} in {o.scan}: {e}")
                    continue
                manual.append(Observation(o.scan, p.name, tuple(o.xyz), use=o.use, sigma_mm=sigma, note=o.note,
                                          kind=o.kind, position=o.position, position_id=o.position_id, source=o.source if o.position_key or (o.source and " (" in o.source) else ""))
        errors, _warnings = check_manual_markers(root, manual)
        problems += errors
        if problems:
            raise ValueError("reference points not saved: " + "; ".join(problems))
        ms = load_markers(root) or MarkerSet()
        stickers = [o for o in ms.observations if o.kind == STICKER]
        before = manual_digest([o for o in ms.observations if o.kind != STICKER])
        if based_on is not None and before != based_on:
            raise ChangedMeanwhile("markers.json's cones changed since the reference points were read (saved from "
                                   "another window?): nothing was written; read them again and make the change again")
        # the commit record first (references.json), then markers.json: see the module's docstring
        rpath = save_references(root, replace(refs, sync={"before": before, "after": manual_digest(manual)}))
        mpath = save_markers(root, MarkerSet(manual + stickers, sigma_mm=ms.sigma_mm))
        return mpath, rpath

