"""Manage a scan’s editable planes and its last saved state."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any
import numpy as np
from cloudet.core.plyio import vertex_row_indices
from cloudet.data.cloud_identity import CloudSource
from cloudet.data.files import json_bytes
from cloudet.data.mark_planes.fit_records import fit_content


log = logging.getLogger(__name__)


ENTITY_KINDS = ("plane", "circle")


FOCUS_KINDS = ("plane", "circle")


def _frozen(self, *_args, **_kwargs):
    raise TypeError("model values are read-only; change them with a ProjectModel command")


class FrozenDict(dict):
    """A ``dict`` that refuses mutation (reads, ``dict(x)`` and JSON work as usual)."""

    __slots__ = ()
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _frozen

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (FrozenDict, (dict(self),))


class FrozenList(list):
    """A ``list`` that refuses mutation."""

    __slots__ = ()
    __setitem__ = __delitem__ = append = extend = insert = remove = pop = clear = _frozen
    sort = reverse = __iadd__ = __imul__ = _frozen

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (FrozenList, (list(self),))


def _read_only_view(array: np.ndarray) -> np.ndarray:
    if not array.flags.writeable:
        return array
    view = array.view()
    view.flags.writeable = False
    return view


def freeze(value: Any) -> Any:
    """Deep-freeze: dict → :class:`FrozenDict`, list → :class:`FrozenList`, array → read-only view.

    Already-frozen values are returned as they are (so unchanged parts keep
    their identity). Arrays are not copied; the caller hands over ownership.
    """
    if isinstance(value, (FrozenDict, FrozenList)):
        return value
    if isinstance(value, Mapping):
        return FrozenDict({k: freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return FrozenList(freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(value)
    if isinstance(value, np.ndarray):
        return _read_only_view(value)
    return value


def thaw(value: Any) -> Any:
    """Deep mutable copy of a frozen value. Arrays stay shared and read-only."""
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, list):
        return [thaw(v) for v in value]
    if isinstance(value, tuple):
        return tuple(thaw(v) for v in value)
    return value


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _optional_array(value, dtype) -> np.ndarray | None:
    return None if value is None else _read_only_view(np.asarray(value, dtype=dtype))


def entity_list(fit: Mapping | None, kind: str) -> Sequence[Mapping]:
    """Entities of ``kind`` (``plane`` or ``circle``) in a fit, or ()."""
    if not fit:
        return ()
    if kind == "plane":
        plane = fit.get("plane")
        return () if plane is None else (plane,)
    return fit.get("circles") or ()


def entity_indices(fit: Mapping | None, kind: str) -> list[int]:
    """The ``<kind>_index`` values of the entities of ``kind``."""
    key = f"{kind}_index"
    return [int(e.get(key, k)) for k, e in enumerate(entity_list(fit, kind))]


class _PlaneWithFit:
    fit: Mapping | None

    def entities(self, kind: str) -> Sequence[Mapping]:
        """Return the fitted entities of the requested kind."""
        return entity_list(self.fit, kind)


@dataclass(frozen=True, eq=False)
class PlaneRegion(_PlaneWithFit):
    """One picked plane. ``extras`` holds GUI-only values that are never saved."""

    id: int
    name: str
    indices: np.ndarray
    clicked: np.ndarray | None = None
    coarse_plane: np.ndarray | None = None
    fit: Mapping | None = None
    extras: Mapping = field(default_factory=FrozenDict)

    def __post_init__(self):
        set_ = object.__setattr__
        set_(self, "id", int(self.id))
        set_(self, "name", str(self.name))
        set_(self, "indices", _read_only_view(vertex_row_indices(self.indices, label=f"plane {self.id}")))
        set_(self, "clicked", _optional_array(self.clicked, np.float64))
        set_(self, "coarse_plane", _optional_array(self.coarse_plane, np.float64))
        set_(self, "fit", freeze(self.fit) if self.fit else None)
        set_(self, "extras", freeze(dict(self.extras or {})))

    def to_dict(self) -> dict:
        """Mutable GUI-style dict (fit thawed; arrays stay read-only)."""
        out = {
            "id": self.id,
            "name": self.name,
            "indices": self.indices,
            "clicked": self.clicked,
            "coarse_plane": self.coarse_plane,
            "fit": None if self.fit is None else thaw(self.fit),
        }
        out.update(thaw(self.extras))
        return out

    def entity(self, kind: str, index: int) -> Mapping | None:
        """Find an entity by its recorded index, allowing for removed entities."""
        key = f"{kind}_index"
        for position, entity in enumerate(self.entities(kind)):
            if int(entity.get(key, position)) == int(index):
                return entity
        return None

    @cached_property
    def digest(self) -> str:
        """Identify the plane contents used by the repository."""
        digest = hashlib.sha1()
        digest.update(json_bytes([self.id, self.name]))
        digest.update(self.indices.tobytes())
        for array in (self.clicked, self.coarse_plane):
            digest.update(b"-" if array is None else array.tobytes())
        fit = None if self.fit is None else fit_content(thaw(self.fit), self.indices)
        digest.update(json_bytes(fit, default=_json_default))
        return digest.hexdigest()


@dataclass(frozen=True)
class PlaneSummary(_PlaneWithFit):
    """What previews need of a plane (no point indices)."""

    id: int
    name: str
    n_points: int
    fit: Mapping | None

    @classmethod
    def of(cls, g: PlaneRegion) -> PlaneSummary:
        """Summarize a plane without retaining its point indices."""
        return cls(g.id, g.name, int(len(g.indices)), g.fit)

    @classmethod
    def from_doc(cls, d: Mapping) -> PlaneSummary:
        """Read the label, point count and fit used by the plane preview."""
        fit = d.get("fit")
        return cls(
            int(d["plane_id"]),
            str(d.get("name") or f"p{d['plane_id']}"),
            int(d.get("num_points") or 0),
            freeze(fit) if isinstance(fit, Mapping) and fit else None,
        )

    def doc(self) -> dict:
        """PlaneRegion-document form (``plane_id`` / ``name`` / ``fit``), as saved files read."""
        return {"plane_id": self.id, "name": self.name, "fit": thaw(self.fit) if self.fit else None}


def fingerprint(planes: Sequence[PlaneRegion]) -> str:
    """Order-independent digest of a plane set."""
    digest = hashlib.sha1()
    for plane in sorted(planes, key=lambda plane: plane.id):
        digest.update(plane.digest.encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class ScanView:
    """Per-scan UI state that must survive a scan switch.

    The active plane remains selected while its markers are inspected.
    """

    active_plane_id: int | None = None
    focus: str = "plane"
    circle_index: int = 0
    hidden: frozenset[int] = frozenset()
    selected_planes: frozenset[int] = frozenset()
    selected_circles: frozenset[int] = frozenset()

def _normalize_view(view: ScanView, planes: Sequence[PlaneRegion]) -> ScanView:
    ids = [plane.id for plane in planes]
    active = view.active_plane_id
    selected = view.selected_planes & set(ids)
    if active not in ids:
        active = min(selected) if selected else ids[0] if ids else None
        if active is not None and not selected:
            selected = frozenset({active})
    active_plane = next((plane for plane in planes if plane.id == active), None)
    fit = None if active_plane is None else active_plane.fit
    circles = entity_indices(fit, "circle")
    circle = view.circle_index if view.circle_index in circles else (circles[0] if circles else 0)
    focus = view.focus if view.focus in FOCUS_KINDS else "plane"
    if focus == "circle" and not circles:
        focus = "plane"
    selected_circles = frozenset()
    if focus == "circle":
        selected_circles = frozenset({circle})
        if active == view.active_plane_id:
            selected_circles |= view.selected_circles.intersection(circles)
    return ScanView(
        active_plane_id=active,
        focus=focus,
        circle_index=circle,
        hidden=frozenset(view.hidden) & set(ids),
        selected_planes=selected,
        selected_circles=selected_circles,
    )


@dataclass(frozen=True)
class ScanDoc:
    """Edit state of one scan. Build with :meth:`make` (normalizes)."""

    planes: tuple[PlaneRegion, ...]
    next_plane_id: int
    view: ScanView
    # the readable planes the repository holds: id -> digest. Saving writes
    # the planes whose digest differs and deletes the ids no longer in
    # ``planes`` (deleted in this session); unchanged planes are not touched.
    disk: Mapping[int, str] = field(default_factory=FrozenDict)
    # planes the repository has but could not read: id -> reason. They are
    # never deleted or overwritten, and their ids are never reused.
    unreadable: Mapping[int, str] = field(default_factory=FrozenDict)
    point_source: CloudSource | None = None

    @classmethod
    def make(
        cls,
        planes: Sequence[PlaneRegion],
        *,
        disk: Mapping[int, str],
        view: ScanView = ScanView(),
        next_plane_id: int = 0,
        unreadable: Mapping[int, str] | None = None,
        point_source: CloudSource | None = None,
    ) -> ScanDoc:
        """Build a scan state with consistent plane IDs and a valid selection."""
        planes = tuple(sorted(planes, key=lambda plane: plane.id))
        ids = [plane.id for plane in planes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate plane ids: {ids}")
        unreadable = FrozenDict({int(k): str(v) for k, v in (unreadable or {}).items()})
        clash = set(ids) & set(unreadable)
        if clash:
            raise ValueError(f"plane ids {sorted(clash)} belong to unreadable planes on disk")
        next_id = max([int(next_plane_id), *(i + 1 for i in ids), *(i + 1 for i in unreadable)])
        return cls(
            planes=planes,
            next_plane_id=next_id,
            view=_normalize_view(view, planes),
            disk=FrozenDict({int(k): str(v) for k, v in disk.items()}),
            unreadable=unreadable,
            point_source=point_source,
        )

    @classmethod
    def loaded(cls, scan: LoadedScan | Sequence[PlaneRegion]) -> ScanDoc:
        """A doc that matches disk."""
        if not isinstance(scan, LoadedScan):
            scan = LoadedScan(tuple(scan))
        return cls.make(scan.planes, disk={g.id: g.digest for g in scan.planes}, unreadable=scan.unreadable)

    @cached_property
    def fingerprint(self) -> str:
        """Identify the current contents of the edited planes."""
        return fingerprint(self.planes)

    @cached_property
    def disk_fp(self) -> str:
        """:func:`fingerprint` of what the repository holds."""
        digest = hashlib.sha1()
        for plane_id in sorted(self.disk):
            digest.update(self.disk[plane_id].encode())
        return digest.hexdigest()

    def changed_planes(self) -> tuple[PlaneRegion, ...]:
        """Groups whose content differs from the repository (new or edited)."""
        return tuple(plane for plane in self.planes if self.disk.get(plane.id) != plane.digest)

    def deleted_ids(self) -> tuple[int, ...]:
        """Ids the repository holds that this session deleted."""
        return tuple(sorted(set(self.disk) - set(self.ids)))

    def changed_plane_ids(self) -> set[int]:
        """Identify the individual planes a save would write or delete."""
        return {plane.id for plane in self.changed_planes()} | set(self.deleted_ids())

    @property
    def dirty(self) -> bool:
        """Tell whether the plane contents or identities differ from disk."""
        return self.fingerprint != self.disk_fp

    @property
    def ids(self) -> tuple[int, ...]:
        """List the plane IDs in the current edit state."""
        return tuple(plane.id for plane in self.planes)

    def plane(self, gid: int) -> PlaneRegion:
        """Require an editable plane with the requested ID."""
        for plane in self.planes:
            if plane.id == gid:
                return plane
        raise KeyError(f"no plane {gid}")

    def evolve(self, *, planes: Sequence[PlaneRegion] | None = None, view: ScanView | None = None) -> ScanDoc:
        """Adopt edits while keeping the saved version and reserving IDs."""
        return ScanDoc.make(
            self.planes if planes is None else planes,
            disk=self.disk,
            view=self.view if view is None else view,
            next_plane_id=self.next_plane_id,
            unreadable=self.unreadable,
            point_source=self.point_source,
        )


@dataclass(frozen=True)
class LoadedScan:
    """What a repository read for one scan."""

    planes: tuple[PlaneRegion, ...] = ()
    unreadable: Mapping[int, str] = field(default_factory=dict)  # id -> reason
