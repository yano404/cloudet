"""Group state."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any
import numpy as np
from cloudet.data.files import json_bytes
from cloudet.data.store import jsonable_fit_summary
from cloudet.data.layout import PHASE_MEASURE, PHASE_REGISTER


log = logging.getLogger(__name__)


PHASES = (PHASE_REGISTER, PHASE_MEASURE)


ENTITY_KINDS = ("plane", "cylinder", "circle")


FOCUS_KINDS = ("group", *ENTITY_KINDS)


def _frozen(self, *_a, **_k):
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


def _ro(a: np.ndarray) -> np.ndarray:
    if not a.flags.writeable:
        return a
    v = a.view()
    v.flags.writeable = False
    return v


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
        return _ro(value)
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


def _json_default(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def _opt_array(v, dtype) -> np.ndarray | None:
    return None if v is None else _ro(np.asarray(v, dtype=dtype))


def entity_list(fit: Mapping | None, kind: str) -> Sequence[Mapping]:
    """Entities of ``kind`` (``plane`` / ``cylinder`` / ``circle``) in a fit, or ()."""
    if not fit:
        return ()
    return fit.get(f"{kind}s") or ()


def entity_indices(fit: Mapping | None, kind: str) -> list[int]:
    """The ``<kind>_index`` values of the entities of ``kind``."""
    key = f"{kind}_index"
    return [int(e.get(key, k)) for k, e in enumerate(entity_list(fit, kind))]


_GROUP_FIELDS = ("id", "name", "indices", "clicked", "coarse_plane", "fit")


_VIEW_KEYS = ("visible", "color")


@dataclass(frozen=True, eq=False)
class Group:
    """One picked group. ``extras`` holds GUI-only values that are never saved."""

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
        set_(self, "indices", _ro(np.asarray(self.indices, dtype=np.int64)))
        set_(self, "clicked", _opt_array(self.clicked, np.float64))
        set_(self, "coarse_plane", _opt_array(self.coarse_plane, np.float64))
        set_(self, "fit", freeze(self.fit) if self.fit else None)
        set_(self, "extras", freeze(dict(self.extras or {})))

    @classmethod
    def from_dict(cls, g: Mapping) -> Group:
        """From a GUI group dict; unknown keys go to ``extras``, view keys are dropped."""
        extras = {k: v for k, v in g.items() if k not in _GROUP_FIELDS and k not in _VIEW_KEYS}
        return cls(
            id=g["id"],
            name=g.get("name", f"G{g['id']}"),
            indices=g.get("indices", np.zeros(0, dtype=np.int64)),
            clicked=g.get("clicked"),
            coarse_plane=g.get("coarse_plane"),
            fit=g.get("fit"),
            extras=extras,
        )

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

    def entities(self, kind: str) -> Sequence[Mapping]:
        return entity_list(self.fit, kind)

    def entity(self, kind: str, index: int) -> Mapping | None:
        key = f"{kind}_index"
        for k, e in enumerate(self.entities(kind)):
            if int(e.get(key, k)) == int(index):
                return e
        return None

    @cached_property
    def digest(self) -> str:
        """Digest of the saved content (not ``extras``)."""
        h = hashlib.sha1()
        h.update(json_bytes([self.id, self.name]))
        h.update(self.indices.tobytes())
        for a in (self.clicked, self.coarse_plane):
            h.update(b"-" if a is None else a.tobytes())
        fit = None if self.fit is None else jsonable_fit_summary(thaw(self.fit))
        h.update(json_bytes(fit, default=_json_default))
        return h.hexdigest()


@dataclass(frozen=True)
class GroupSummary:
    """What previews need of a group (no point indices)."""

    id: int
    name: str
    n_points: int
    fit: Mapping | None

    @classmethod
    def of(cls, g: Group) -> GroupSummary:
        return cls(g.id, g.name, int(len(g.indices)), g.fit)

    @classmethod
    def from_doc(cls, d: Mapping) -> GroupSummary:
        fit = d.get("fit")
        return cls(
            int(d["group_id"]),
            str(d.get("name") or f"G{d['group_id']}"),
            int(d.get("num_points") or 0),
            freeze(fit) if isinstance(fit, Mapping) and fit else None,
        )

    def entities(self, kind: str) -> Sequence[Mapping]:
        return entity_list(self.fit, kind)

    def doc(self) -> dict:
        """Group-document form (``group_id`` / ``name`` / ``fit``), as saved files read."""
        return {"group_id": self.id, "name": self.name, "fit": thaw(self.fit) if self.fit else None}


def fingerprint(groups: Sequence[Group]) -> str:
    """Order-independent digest of a group set."""
    h = hashlib.sha1()
    for g in sorted(groups, key=lambda g: g.id):
        h.update(g.digest.encode())
    return h.hexdigest()


@dataclass(frozen=True)
class ScanView:
    """Per-scan UI state that must survive a scan switch.

    ``focus`` is the tree row kind; ``<kind>_index`` is the current entity of
    that kind in the active group (the ``<kind>_index`` value, not a position).
    """

    active_group_id: int | None = None
    focus: str = "group"
    plane_index: int = 0
    cylinder_index: int = 0
    circle_index: int = 0
    hidden: frozenset[int] = frozenset()

    def index(self, kind: str) -> int:
        return int(getattr(self, f"{kind}_index"))


def _normalize_view(view: ScanView, groups: Sequence[Group]) -> ScanView:
    ids = [g.id for g in groups]
    active = view.active_group_id
    if active not in ids:
        active = ids[0] if ids else None
    g = next((x for x in groups if x.id == active), None)
    fit = None if g is None else g.fit
    idx = {}
    for kind in ENTITY_KINDS:
        valid = entity_indices(fit, kind)
        cur = view.index(kind)
        idx[kind] = cur if cur in valid else (valid[0] if valid else 0)
    focus = view.focus if view.focus in FOCUS_KINDS else "group"
    if g is None:
        focus = "group"
    elif focus == "circle" and not entity_indices(fit, "circle"):
        focus = "plane" if entity_indices(fit, "plane") else "group"
    elif focus in ("plane", "cylinder") and not entity_indices(fit, focus):
        focus = "group"
    return ScanView(
        active_group_id=active,
        focus=focus,
        plane_index=idx["plane"],
        cylinder_index=idx["cylinder"],
        circle_index=idx["circle"],
        hidden=frozenset(view.hidden) & set(ids),
    )


@dataclass(frozen=True)
class ScanDoc:
    """Edit state of one scan in one phase. Build with :meth:`make` (normalizes)."""

    groups: tuple[Group, ...]
    next_group_id: int
    view: ScanView
    # the readable groups the repository holds: id -> digest. Saving writes
    # the groups whose digest differs and deletes the ids no longer in
    # ``groups`` (deleted in this session); unchanged groups are not touched.
    disk: Mapping[int, str] = field(default_factory=FrozenDict)
    # groups the repository has but could not read: id -> reason. They are
    # never deleted or overwritten, and their ids are never reused.
    unreadable: Mapping[int, str] = field(default_factory=FrozenDict)

    @classmethod
    def make(
        cls,
        groups: Sequence[Group],
        *,
        disk: Mapping[int, str],
        view: ScanView = ScanView(),
        next_group_id: int = 0,
        unreadable: Mapping[int, str] | None = None,
    ) -> ScanDoc:
        groups = tuple(sorted(groups, key=lambda g: g.id))
        ids = [g.id for g in groups]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate group ids: {ids}")
        unreadable = FrozenDict({int(k): str(v) for k, v in (unreadable or {}).items()})
        clash = set(ids) & set(unreadable)
        if clash:
            raise ValueError(f"group ids {sorted(clash)} belong to unreadable groups on disk")
        next_id = max([int(next_group_id), *(i + 1 for i in ids), *(i + 1 for i in unreadable)])
        return cls(
            groups=groups,
            next_group_id=next_id,
            view=_normalize_view(view, groups),
            disk=FrozenDict({int(k): str(v) for k, v in disk.items()}),
            unreadable=unreadable,
        )

    @classmethod
    def loaded(cls, scan: LoadedScan | Sequence[Group]) -> ScanDoc:
        """A doc that matches disk."""
        if not isinstance(scan, LoadedScan):
            scan = LoadedScan(tuple(scan))
        return cls.make(scan.groups, disk={g.id: g.digest for g in scan.groups}, unreadable=scan.unreadable)

    @cached_property
    def fingerprint(self) -> str:
        return fingerprint(self.groups)

    @cached_property
    def disk_fp(self) -> str:
        """:func:`fingerprint` of what the repository holds."""
        h = hashlib.sha1()
        for gid in sorted(self.disk):
            h.update(self.disk[gid].encode())
        return h.hexdigest()

    def changed_groups(self) -> tuple[Group, ...]:
        """Groups whose content differs from the repository (new or edited)."""
        return tuple(g for g in self.groups if self.disk.get(g.id) != g.digest)

    def deleted_ids(self) -> tuple[int, ...]:
        """Ids the repository holds that this session deleted."""
        return tuple(sorted(set(self.disk) - set(self.ids)))

    @property
    def dirty(self) -> bool:
        return self.fingerprint != self.disk_fp

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(g.id for g in self.groups)

    def group(self, gid: int) -> Group:
        for g in self.groups:
            if g.id == gid:
                return g
        raise KeyError(f"no group {gid}")

    def evolve(self, *, groups: Sequence[Group] | None = None, view: ScanView | None = None) -> ScanDoc:
        return ScanDoc.make(
            self.groups if groups is None else groups,
            disk=self.disk,
            view=self.view if view is None else view,
            next_group_id=self.next_group_id,
            unreadable=self.unreadable,
        )


@dataclass(frozen=True)
class LoadedScan:
    """What a repository read for one scan."""

    groups: tuple[Group, ...] = ()
    unreadable: Mapping[int, str] = field(default_factory=dict)  # id -> reason
