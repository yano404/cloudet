"""Load the fitted planes, cylinders and circles of a group."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from cloudet.core.circle import Circle
from cloudet.core.cylinder import Cylinder
from cloudet.core.plane import Plane
from cloudet.data.schema import (
    circle_from_json,
    circle_to_json,
    cylinder_from_json,
    cylinder_to_json,
    plane_from_json,
    plane_to_json,
)
from cloudet.data.group_files import GroupFiles, recover, scan_group_docs, warn_unreadable
from cloudet.data.group_storage import group_files_for_id


@dataclass(frozen=True)
class FittedPlane:
    """One fitted plane loaded from a saved group JSON."""

    group_id: int
    group_name: str
    plane_index: int
    plane: Plane
    quality: dict


@dataclass(frozen=True)
class FittedCylinder:
    """One fitted cylinder loaded from a saved group JSON."""

    group_id: int
    group_name: str
    cylinder_index: int
    cylinder: Cylinder
    quality: dict


@dataclass(frozen=True)
class FittedCircle:
    """One fitted circle loaded from a saved group JSON."""

    group_id: int
    group_name: str
    circle_index: int
    circle: Circle
    quality: dict


def load_group_doc(project_dir: str | Path, group_id: int) -> dict | None:
    """The document of group ``group_id`` (None if there is none; raises when it is unreadable)."""
    files = group_files_for_id(project_dir, group_id)
    return None if files is None else files.doc


def load_group_docs(project_dir: str | Path) -> list[dict]:
    """Readable group documents (sorted by group_id).

    Readability is decided once, in :func:`cloudet.data.group_files.scan_group_files`;
    unreadable groups are skipped with a warning, so one broken file does not
    stop registration, markers or the CLI.
    """
    recover(Path(project_dir))
    groups_dir = Path(project_dir) / "groups"
    if not groups_dir.is_dir():
        raise FileNotFoundError(f"no groups/ directory in {project_dir}")
    docs, bad = scan_group_docs(Path(project_dir))
    warn_unreadable(Path(project_dir), bad)
    return docs


def load_group_fit(
    project_dir: str | Path,
    group_id: int,
    group_indices: np.ndarray | None = None,
    files: GroupFiles | None = None,
) -> dict | None:
    """Restore ``fit`` (planes, cylinders, circles) from a saved group.

    Attaches each entity's inliers from the file its json names. Returns None
    when the group has no fit entities. An entity that cannot be read raises
    (the caller marks the whole group unreadable). ``files``: the group as
    already read (its json is not read again).
    """
    files = files if files is not None else group_files_for_id(project_dir, group_id)
    if files is None:
        return None
    fit = files.doc.get("fit")
    if not isinstance(fit, dict):
        return None

    def _stored(kind: str, index: int) -> np.ndarray | None:
        path = files.inliers.get((kind, int(index)))
        return None if path is None else np.load(path)

    gidx = None if group_indices is None else np.asarray(group_indices, dtype=np.int64)
    sorter = None  # stable argsort of gidx, made on first use

    def _local_of(src: np.ndarray) -> np.ndarray | None:
        """Positions of ``src`` in the group (the last one for repeated values); None if any is missing."""
        nonlocal sorter
        if sorter is None:
            # group indices are usually ascending already (picks, merges)
            ascending = len(gidx) < 2 or bool(np.all(gidx[1:] > gidx[:-1]))
            sorter = slice(None) if ascending else np.argsort(gidx, kind="stable")
        ordered = gidx[sorter]
        pos = np.searchsorted(ordered, src, side="right") - 1
        if len(src) and (pos.min() < 0 or not np.array_equal(ordered[np.maximum(pos, 0)], src)):
            return None
        if isinstance(sorter, slice):
            return pos.astype(np.int64, copy=False)
        return sorter[pos].astype(np.int64, copy=False)

    def _attach_inliers(entry: dict, src: np.ndarray | None) -> None:
        if src is None:
            return
        src = np.asarray(src, dtype=np.int64)
        entry["inlier_source"] = src
        entry["inlier_n"] = int(len(src))
        if gidx is not None:
            local = _local_of(src)
            if local is not None:
                entry["inlier_local"] = local

    planes: list[dict] = []
    raw_planes = fit.get("planes")
    if isinstance(raw_planes, list):
        for p in raw_planes:
            plane_from_json(p)  # raises: a group is never loaded with planes dropped
            entry = dict(p)
            pi = int(entry.get("plane_index", 0))
            _attach_inliers(entry, _stored("planes", pi))
            planes.append(entry)

    cylinders: list[dict] = []
    for c in fit.get("cylinders") or []:
        cyl = cylinder_from_json(c)  # raises instead of dropping the cylinder
        entry = dict(c)
        entry.update(cylinder_to_json(cyl))
        ci = int(entry.get("cylinder_index", 0))
        _attach_inliers(entry, _stored("cylinders", ci))
        cylinders.append(entry)

    circles: list[dict] = []
    for c in fit.get("circles") or []:
        cir = circle_from_json(c)  # raises instead of dropping the circle
        entry = dict(c)
        entry.update(circle_to_json(cir))
        ci = int(entry.get("circle_index", 0))
        _attach_inliers(entry, _stored("circles", ci))
        circles.append(entry)

    if not planes and not cylinders and not circles:
        return None
    out: dict = {"planes": planes}
    if cylinders:
        out["cylinders"] = cylinders
    if circles:
        out["circles"] = circles
    return out


def _planes_from_fit(fit: dict | None, *, group_label: str) -> list[dict]:
    if fit is None:
        raise ValueError(f"{group_label}: no fit summary saved; run Fit then save")
    planes = fit.get("planes")
    if isinstance(planes, list) and planes:
        return planes
    # Legacy flat fit without planes[] cannot drive geometry reduction unless abcd/normal present.
    try:
        plane = plane_from_json(fit)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f"{group_label}: fit has no planes[] with normal/d "
            "(re-Fit and save, or use a project with fit.planes entries)"
        ) from e
    return [{
        "plane_index": 0,
        **plane_to_json(plane),
        "status": fit.get("status"),
        "mad_sigma_mm": fit.get("mad_sigma_mm"),
        "threshold_mm": fit.get("threshold_mm"),
        "reasons": fit.get("reasons", []),
        "bimodal": fit.get("bimodal", False),
        "n_points": fit.get("n_points"),
    }]


def load_fitted_plane(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
    plane_index: int = 0,
) -> FittedPlane:
    """Resolve one fitted plane by group name or id.

    Default ``plane_index=0`` selects the dominant / only plane in a group.
    """
    if (name is None) == (group_id is None):
        raise ValueError("provide exactly one of name= or group_id=")

    docs = load_group_docs(project_dir)
    if name is not None:
        matches = [d for d in docs if str(d.get("name", "")) == name]
        if not matches:
            known = [str(d.get("name", f"G{d['group_id']}")) for d in docs]
            raise KeyError(f"no group named {name!r} (known: {known})")
        if len(matches) > 1:
            raise ValueError(f"multiple groups named {name!r}; use group_id=")
        doc = matches[0]
    else:
        matches = [d for d in docs if int(d["group_id"]) == int(group_id)]
        if not matches:
            raise KeyError(f"no group_id={group_id}")
        doc = matches[0]

    label = f"group {doc.get('name', doc['group_id'])!r}"
    planes = _planes_from_fit(doc.get("fit"), group_label=label)
    try:
        entry = next(p for p in planes if int(p.get("plane_index", 0)) == int(plane_index))
    except StopIteration as e:
        indices = [int(p.get("plane_index", 0)) for p in planes]
        raise KeyError(
            f"{label}: no plane_index={plane_index} (have {indices})"
        ) from e
    try:
        plane = plane_from_json(entry)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{label} plane {plane_index}: missing normal/d (or abcd)") from e

    quality = {
        "status": entry.get("status"),
        "mad_sigma_mm": entry.get("mad_sigma_mm"),
        "threshold_mm": entry.get("threshold_mm"),
        "reasons": entry.get("reasons", []),
        "bimodal": entry.get("bimodal", False),
        "n_points": entry.get("n_points"),
    }
    return FittedPlane(
        group_id=int(doc["group_id"]),
        group_name=str(doc.get("name", f"G{doc['group_id']}")),
        plane_index=int(plane_index),
        plane=plane,
        quality=quality,
    )


def _resolve_group_doc(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
) -> dict:
    if (name is None) == (group_id is None):
        raise ValueError("provide exactly one of name= or group_id=")
    docs = load_group_docs(project_dir)
    if name is not None:
        matches = [d for d in docs if str(d.get("name", "")) == name]
        if not matches:
            known = [str(d.get("name", f"G{d['group_id']}")) for d in docs]
            raise KeyError(f"no group named {name!r} (known: {known})")
        if len(matches) > 1:
            raise ValueError(f"multiple groups named {name!r}; use group_id=")
        return matches[0]
    matches = [d for d in docs if int(d["group_id"]) == int(group_id)]
    if not matches:
        raise KeyError(f"no group_id={group_id}")
    return matches[0]


def load_fitted_cylinder(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
    cylinder_index: int = 0,
) -> FittedCylinder:
    """Resolve one fitted cylinder by group name or id."""
    doc = _resolve_group_doc(project_dir, name=name, group_id=group_id)
    label = f"group {doc.get('name', doc['group_id'])!r}"
    fit = doc.get("fit") or {}
    cylinders = fit.get("cylinders")
    if not isinstance(cylinders, list) or not cylinders:
        raise ValueError(f"{label}: no fit.cylinders[]; run cylinder Fit then save")
    try:
        entry = next(
            c for c in cylinders if int(c.get("cylinder_index", 0)) == int(cylinder_index)
        )
    except StopIteration as e:
        indices = [int(c.get("cylinder_index", 0)) for c in cylinders]
        raise KeyError(
            f"{label}: no cylinder_index={cylinder_index} (have {indices})"
        ) from e
    cyl = cylinder_from_json(entry)
    quality = {
        "status": entry.get("status"),
        "mad_sigma_mm": entry.get("mad_sigma_mm"),
        "threshold_mm": entry.get("threshold_mm"),
        "reasons": entry.get("reasons", []),
        "n_points": entry.get("n_points"),
        "diameter_fixed": bool(entry.get("diameter_fixed", False)),
    }
    return FittedCylinder(
        group_id=int(doc["group_id"]),
        group_name=str(doc.get("name", f"G{doc['group_id']}")),
        cylinder_index=int(cylinder_index),
        cylinder=cyl,
        quality=quality,
    )


def load_fitted_circle(
    project_dir: str | Path,
    *,
    name: str | None = None,
    group_id: int | None = None,
    circle_index: int = 0,
) -> FittedCircle:
    """Resolve one fitted circle by group name or id."""
    doc = _resolve_group_doc(project_dir, name=name, group_id=group_id)
    label = f"group {doc.get('name', doc['group_id'])!r}"
    fit = doc.get("fit") or {}
    circles = fit.get("circles")
    if not isinstance(circles, list) or not circles:
        raise ValueError(f"{label}: no fit.circles[]; run circle Fit then save")
    try:
        entry = next(
            c for c in circles if int(c.get("circle_index", 0)) == int(circle_index)
        )
    except StopIteration as e:
        indices = [int(c.get("circle_index", 0)) for c in circles]
        raise KeyError(
            f"{label}: no circle_index={circle_index} (have {indices})"
        ) from e
    cir = circle_from_json(entry)
    quality = {
        "status": entry.get("status"),
        "mad_sigma_mm": entry.get("mad_sigma_mm"),
        "threshold_mm": entry.get("threshold_mm"),
        "reasons": entry.get("reasons", []),
        "n_points": entry.get("n_points"),
        "diameter_fixed": bool(entry.get("diameter_fixed", False)),
        "center_sigma_mm": entry.get("center_sigma_mm"),
        "normal_offset_mm": entry.get("normal_offset_mm"),
    }
    return FittedCircle(
        group_id=int(doc["group_id"]),
        group_name=str(doc.get("name", f"G{doc['group_id']}")),
        circle_index=int(circle_index),
        circle=cir,
        quality=quality,
    )
