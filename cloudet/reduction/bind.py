"""A group's fitted face taken into a reduction session (no Qt).

The per-scan Reduce panel imports a fit of a group in memory (:func:`bind_fit`), and resolves a
recipe's faces from those groups before the saved ones (:func:`face_from_groups`, the ``bind_face``
of :meth:`~cloudet.reduction.session.ReductionSession.apply_recipe`). A group is the window's dict:
``id``, ``name`` and ``fit`` (``planes`` / ``cylinders`` / ``circles``, each with its index).
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from cloudet.core.circle import Circle
from cloudet.core.cylinder import Cylinder
from cloudet.project.schema import circle_from_json, cylinder_from_json, plane_from_json
from cloudet.reduction.geometry import Line
from cloudet.reduction.session import (
    ReductionSession,
    scanned_circle_point_record,
    scanned_cylinder_line_record,
    scanned_plane_record,
)

__all__ = ["QUALITY_KEYS", "FaceRefused", "bind_fit", "face_from_groups", "fit_entry", "parse_fit_key"]

# The fit's quality figures a scanned entity keeps.
QUALITY_KEYS = ("status", "mad_sigma_mm", "threshold_mm", "n_points", "bimodal", "reasons")
# kind -> (the fit's list, the index field of its entries)
_LISTS = {"plane": ("planes", "plane_index"), "cylinder": ("cylinders", "cylinder_index"),
          "circle": ("circles", "circle_index")}
_SHORT = {"plane": "p", "cylinder": "cyl", "circle": "cir"}


class FaceRefused(ValueError):
    """A recipe face or a fit key that names what is not there or is not allowed here (for the user to
    fix); any other error while binding is a bug."""


def parse_fit_key(key: str) -> tuple[str, int, int]:
    """``(kind, group id, index)`` of a fit key ``"plane:6:0"`` (``cylinder:…``, ``circle:…``), or of
    the older plane key ``"6:0"``."""
    parts = str(key).split(":")
    if len(parts) == 2:
        kind, gid, idx = "plane", parts[0], parts[1]
    elif len(parts) == 3:
        kind, gid, idx = parts
    else:
        raise FaceRefused(f"bad Groups fit key: {key!r}")
    kind = kind.lower()
    if kind not in _LISTS:
        raise FaceRefused(f"unsupported Groups fit kind {kind!r}")
    return kind, int(gid), int(idx or 0)


def fit_entry(group: dict, kind: str, index: int) -> dict | None:
    """The fit entry ``kind`` number ``index`` of ``group`` (None if it has none)."""
    key, field = _LISTS[kind]
    entries = (group.get("fit") or {}).get(key) or []
    return next((e for e in entries if int(e.get(field, 0)) == int(index)), None)


def _quality(entry: dict) -> dict:
    return {k: entry.get(k) for k in QUALITY_KEYS if entry.get(k) is not None}


def _required(group: dict, kind: str, index: int, where: str) -> dict:
    entry = fit_entry(group, kind, index)
    if entry is None:
        raise FaceRefused(f"{where}no {_LISTS[kind][1]}={index} on {group['name']}")
    return entry


def bind_fit(session: ReductionSession, group: dict, kind: str, index: int, alias: str, *,
             anchor: np.ndarray | None = None) -> str:
    """Bind fit ``kind`` number ``index`` of ``group`` as ``alias``: a plane, a cylinder's axis (a line)
    or a circle's centre (a point). ``anchor``: where a plane's overlay is drawn. Returns a tag for the
    status line (``"G6 / p0"``)."""
    entry = _required(group, kind, index, "")
    common = dict(group_name=str(group["name"]), group_id=int(group["id"]), quality=_quality(entry))
    if kind == "plane":
        session.bind_scanned(alias, plane_from_json(entry), plane_index=index, anchor=anchor, **common)
    elif kind == "cylinder":
        cyl = cylinder_from_json(entry)
        session.bind_scanned_line(alias, Line(point=cyl.point, direction=cyl.direction), cylinder_index=index,
                                  diameter_mm=float(cyl.diameter_mm), diameter_fixed=bool(cyl.diameter_fixed),
                                  anchor=np.asarray(cyl.point, dtype=np.float64), **common)
    else:
        cir = circle_from_json(entry)
        session.bind_scanned_point(alias, cir.center, circle_index=index, diameter_mm=float(cir.diameter_mm),
                                   diameter_fixed=bool(cir.diameter_fixed), normal=cir.normal, **common)
    return f"{group['name']} / {_SHORT[kind]}{index}"


def _group_of(alias: str, spec: dict, groups: Iterable[dict]) -> dict | None:
    """The group a recipe face names (by ``name`` or ``group_id``), None if no such group."""
    if "scan" in spec or "scans" in spec:  # the open scan's group of that name would be another scan's
        raise FaceRefused(f"faces.{alias}: names a scan: a multi-scan recipe runs with "
                         "`cloudet reduce <project>` (not in the per-scan Reduce panel yet)")
    src = spec.get("from", "group")
    if src != "group":
        raise FaceRefused(f"faces.{alias}: unsupported from={src!r}")
    name, group_id = spec.get("name"), spec.get("group_id")
    if name is not None and group_id is not None:
        raise FaceRefused(f"faces.{alias}: provide name or group_id, not both")
    if name is None and group_id is None:
        raise FaceRefused(f"faces.{alias}: need name or group_id")
    if name is not None:
        matches = [g for g in groups if str(g["name"]) == str(name)]
        if len(matches) > 1:
            raise FaceRefused(f"faces.{alias}: multiple groups named {name!r}")
        return matches[0] if matches else None
    return next((g for g in groups if int(g["id"]) == int(group_id)), None)


def face_from_groups(alias: str, spec, groups: Iterable[dict], anchor_of: Callable[[dict], np.ndarray]):
    """A recipe face resolved from ``groups`` (the ``bind_face`` of ``apply_recipe``): ``(plane, record,
    anchor)``, ``("line" | "point", value, record, anchor)``, or None when no group of that name or id
    has a fit (the saved groups are read instead). ``anchor_of(group)``: where a plane is drawn."""
    if not isinstance(spec, dict):
        raise FaceRefused(f"faces.{alias}: expected object, got {type(spec).__name__}")
    groups = list(groups)
    g = _group_of(alias, spec, groups)
    if g is None or not g.get("fit"):
        return None
    kind = str(spec.get("kind", "plane")).lower()
    kind = "plane" if kind in ("", "face") else kind
    if kind not in _LISTS:
        raise FaceRefused(f"faces.{alias}: unsupported kind={kind!r} (use plane, cylinder, or circle)")
    index = int(spec.get(_LISTS[kind][1], 0))
    entry = _required(g, kind, index, f"faces.{alias}: ")
    common = dict(group_id=int(g["id"]), group_name=str(g["name"]), quality=_quality(entry))
    fixed = bool(spec.get("diameter_fixed", True))
    if kind == "plane":
        plane = plane_from_json(entry)
        return plane, scanned_plane_record(plane, plane_index=index, **common), anchor_of(g)
    if kind == "cylinder":
        cyl = cylinder_from_json(entry)
        if "diameter_mm" in spec:  # the recipe fixes the diameter
            cyl = Cylinder(point=cyl.point, direction=cyl.direction, diameter_mm=float(spec["diameter_mm"]),
                           diameter_fixed=fixed)
        record = scanned_cylinder_line_record(cyl, cylinder_index=index, **common)
        return "line", Line(point=cyl.point, direction=cyl.direction), record, np.asarray(cyl.point, dtype=np.float64)
    cir = circle_from_json(entry)
    if "diameter_mm" in spec:
        cir = Circle(center=cir.center, normal=cir.normal, diameter_mm=float(spec["diameter_mm"]), diameter_fixed=fixed)
    centre = np.asarray(cir.center, dtype=np.float64)
    return "point", centre, scanned_circle_point_record(cir, circle_index=index, **common), centre
