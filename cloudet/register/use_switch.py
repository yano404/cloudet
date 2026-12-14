"""Change an observation's use while preserving the other recorded inputs.

Load each input's write operation only when changing its use.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date as calendar_date
from pathlib import Path

from cloudet.data.markers import ChangedMeanwhile, MarkerSet, load_markers, markers_path, save_markers
from cloudet.data.files import file_digest, project_writer
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.overlap_exclusions import (
    add_edge_exclusion, exclusions_path, load_edge_exclusions, overlap_pair_label,
    remove_edge_exclusion, save_edge_exclusions,
)
from cloudet.data.records import previous_record_path

__all__ = ["set_note", "set_overlap_use", "set_use"]


def _file_digest(path: Path) -> str:
    return file_digest(path) if path.is_file() else ""


def set_use(root: str | Path, key: tuple, use: bool, note: str = "") -> str:
    """Use (or leave out) the observation ``key`` (the table's row key); returns what it says."""
    kind = key[0]
    note = str(note or "").strip()
    if kind == "overlap":
        return _set_overlap(root, key[1:3], use=use, note=note)
    if kind == "cone":
        return _set_cone(root, key[1], key[2], key[3] if len(key) > 3 else "", use=use, note=note if note else None)
    if kind == "sticker":
        return _set_sticker(root, key[1], key[2], use=use, note=note if note else None)
    if kind == "photo":
        from cloudet.register.matching import change_project_match

        change_project_match(root, "include" if use else "exclude", key[1], reason=note, reason_required=False)
        return f"photogrammetry {key[1]} " + ("used again" if use else "left out (its pair excluded)")
    raise ValueError(f"unknown observation {key!r}")


def set_note(root: str | Path, key: tuple, note: str) -> str:
    """The note (reason) of an observation: a cone's or a sticker's note, the reason of an overlap left out."""
    kind = key[0]
    if kind == "overlap":
        return _set_overlap(root, key[1:3], use=None, note=str(note).strip())
    if kind == "cone":
        return _set_cone(root, key[1], key[2], key[3] if len(key) > 3 else "", use=None, note=str(note))
    if kind == "sticker":
        return _set_sticker(root, key[1], key[2], use=None, note=str(note), only_unused=True)
    raise ValueError("this observation's note is set with its use (photogrammetry: the pair's note)")



def set_overlap_use(root, scans, *, use, note="", date=None, reason_required=False):
    """Record the user’s decision and persist the overlap’s use for the next Adjust."""
    date = None if use else date or calendar_date.today().isoformat()
    operation = record_operation(
        "register.overlap.use", targets=tuple(f"scan:{scan}" for scan in sorted(scans)),
        values={"use": use, "note": note, "date": date},
    )
    with publish_project_actions(root, (operation,), (exclusions_path(root),)):
        if use:
            return remove_edge_exclusion(root, *scans)
        return add_edge_exclusion(root, *scans, note, date=date, reason_required=reason_required)


def _set_overlap(root, scans, *, use, note):
    pair = frozenset(scans)
    label = overlap_pair_label(pair)
    if use is not None:
        set_overlap_use(root, scans, use=use, note=note)
        return (f"overlap {label} used again" if use else
                f"overlap {label} left out" + (f" ({note})" if note else ""))
    operation = record_operation(
        "register.overlap.note", targets=tuple(f"scan:{scan}" for scan in sorted(pair)), values={"use": None, "note": note},
    )
    with publish_project_actions(root, (operation,), (exclusions_path(root),)):
        current = load_edge_exclusions(root)
        if not any(row.pair == pair for row in current):
            raise ValueError(f"the overlap {label} is used: a note is its reason when left out")
        save_edge_exclusions(root, [replace(row, reason=note) if row.pair == pair else row for row in current])
        return f"overlap {label}: reason {note!r}"

def _set_cone(root, scan: str, name: str, reading_id: str, *, use, note) -> str:
    from cloudet.register.reference_points import load_reference_points, save_reference_points

    with project_writer(root):
        state = load_reference_points(root)
        edits = len(state.references.edits)
        reading = state.references.change_reading(name, scan, reading_id, use=use, note=note)
        if len(state.references.edits) != edits:
            operation = record_operation(
                "register.cone.note" if use is None else "register.cone.use",
                targets=(f"cone:{reading.reading_id}",),
                values={"scan": scan, "marker": name, "use": reading.use, "note": reading.note},
            )
            save_reference_points(root, state.references, based_on=state.based_on, operation=operation)
    return f"cone {name} in {scan}: " + ("note saved" if use is None else ("used" if use else "left out"))


def _set_sticker(root, scan: str, name: str, *, use, note, only_unused: bool = False) -> str:
    with project_writer(root):

        path = markers_path(root)
        before = _file_digest(path)
        ms = load_markers(root)
        obs = list(ms.observations if ms is not None else [])
        i = next((k for k, o in enumerate(obs) if o.kind == "sticker" and o.scan == scan and o.marker == name), None)
        if i is None:
            raise ValueError(f"no sticker {name} in {scan}")
        o = obs[i]
        if use is True and (not o.has_dot_point() or o.dot_point_error()):
            raise ValueError(f"sticker {name} in {scan} has no silver-dot point: it is read as not used whatever is "
                             "written (Mark: Measure marker points)")
        if only_unused and o.use:
            raise ValueError(f"sticker {name} in {scan} is used: Mark's next export keeps a note only on a sticker set not "
                             "used (untick it to give its reason)")
        obs[i] = replace(o, use=o.use if use is None else bool(use), note=o.note if note is None else note)
        if _file_digest(path) != before:
            raise ChangedMeanwhile("markers.json changed while it was read (saved from another window?): nothing written")
        updated = obs[i]
        action = record_operation("register.sticker.note" if use is None else "register.sticker.use",
                                  targets=(f"sticker:{scan}:{name}",), values={"use": updated.use, "note": updated.note})
        with publish_project_actions(root, (action,), (path, previous_record_path(path))):
            save_markers(root, MarkerSet(obs, sigma_mm=ms.sigma_mm, retired_stickers=ms.retired_stickers))
        return f"sticker {name} in {scan}: " + ("note saved" if use is None else ("used" if use else "left out"))
