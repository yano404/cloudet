"""One way to say whether an observation is used (layout design 12-02: the use check of the OBSERVATIONS table), saved
where each kind keeps it:

* an ICP overlap: registration/excluded_edges.json (left out: recorded with the date; the reason optional);
* a cone: its observation's use in markers.json (through the reference points: references.json keeps the edit,
  when and the value before; saved only over the cones as read);
* a sticker: its observation's use in markers.json (Mark's next export keeps a sticker set not used while its
  circle gives the same point); saved only over the file as read;
* a photogrammetry point: its pair with a sticker excluded / used again in photogrammetry_matches.json (the
  history keeps when and the pair before).

The note is the optional reason: an overlap's recorded reason, a cone's or a sticker's note, the pair's note.
Every change applies at the next Adjust.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from cloudet.project.files import project_writer

__all__ = ["set_note", "set_use"]


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def set_use(root: str | Path, key: tuple, use: bool, note: str = "") -> str:
    """Use (or leave out) the observation ``key`` (the table's row key); returns what it says."""
    kind = key[0]
    note = str(note or "").strip()
    if kind == "overlap":
        from cloudet.registration.edge_exclusions import add_edge_exclusion, pair_text, remove_edge_exclusion

        a, b = key[1], key[2]
        if use:
            remove_edge_exclusion(root, a, b)
            return f"overlap {pair_text(frozenset((a, b)))} used again"
        add_edge_exclusion(root, a, b, note, reason_required=False)
        return f"overlap {pair_text(frozenset((a, b)))} left out" + (f" ({note})" if note else "")
    if kind == "cone":
        return _set_cone(root, key[1], key[2], use=use, note=note if note else None)
    if kind == "sticker":
        return _set_sticker(root, key[1], key[2], use=use, note=note if note else None)
    if kind == "photo":
        from cloudet.objects.matching import change_project_match

        change_project_match(root, "include" if use else "exclude", key[1], reason=note, reason_required=False)
        return f"photogrammetry {key[1]} " + ("used again" if use else "left out (its pair excluded)")
    raise ValueError(f"unknown observation {key!r}")


def set_note(root: str | Path, key: tuple, note: str) -> str:
    """The note (reason) of an observation: a cone's or a sticker's note, the reason of an overlap left out."""
    kind = key[0]
    if kind == "overlap":
        from cloudet.registration.edge_exclusions import load_edge_exclusions, pair_text, save_edge_exclusions

        cur = load_edge_exclusions(root)
        pair = frozenset((key[1], key[2]))
        if not any(x.pair == pair for x in cur):
            raise ValueError(f"the overlap {pair_text(pair)} is used: a note is its reason when left out")
        save_edge_exclusions(root, [replace(x, reason=str(note).strip()) if x.pair == pair else x for x in cur])
        return f"overlap {pair_text(pair)}: reason {note!r}"
    if kind == "cone":
        return _set_cone(root, key[1], key[2], use=None, note=str(note))
    if kind == "sticker":
        return _set_sticker(root, key[1], key[2], use=None, note=str(note), only_unused=True)
    raise ValueError("this observation's note is set with its use (photogrammetry: the pair's note)")


def _set_cone(root, scan: str, name: str, *, use, note) -> str:
    from cloudet.objects.reference_points import load_reference_points, save_reference_points

    st = load_reference_points(root)
    p = st.references.point(name)
    o = next((x for x in p.observations if x.scan == scan), None)
    if o is None:
        raise ValueError(f"no observation of {name} in {scan}")
    st.references.set_observation(name, scan, o.xyz, covariance=o.covariance, use=o.use if use is None else use,
                                  note=o.note if note is None else note, kind=o.kind, source=o.source,
                                  position=o.position, position_id=o.position_id)
    save_reference_points(root, st.references, based_on=st.based_on)
    return f"cone {name} in {scan}: " + ("note saved" if use is None else ("used" if use else "left out"))


def _set_sticker(root, scan: str, name: str, *, use, note, only_unused: bool = False) -> str:
    with project_writer(root):
        from cloudet.registration.markers import ChangedMeanwhile, MarkerSet, load_markers, markers_path
        from cloudet.registration.multiscan import write_markers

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
        write_markers(root, MarkerSet(obs, sigma_mm=ms.sigma_mm))
        return f"sticker {name} in {scan}: " + ("note saved" if use is None else ("used" if use else "left out"))
