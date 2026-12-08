"""Single source of truth for scan edit state (Qt-free).

State ownership and update contract:

- Edit state lives only in :class:`ProjectModel`. The open scan and closed
  scans share one representation (:class:`ScanDoc`).
- Values are immutable. :class:`Group`, :class:`ScanView` and
  :class:`ScanDoc` are frozen; fit payloads are deep-frozen
  (:class:`FrozenDict` / :class:`FrozenList`, read-only arrays), so an
  in-place edit outside a command raises ``TypeError`` / ``ValueError``.
- Only commands write. Each command is atomic and notifies subscribers once,
  after the state is committed. Issuing a command from inside a notification
  raises.
- Queries never write. Queries about an unread scan read the repository and do
  not adopt the result.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from cloudet.project.files import reserve_number
from cloudet.project.group_files import PartialCommit, commit_groups, scan_group_files, warn_unreadable
from cloudet.project.store import (
    SourceInfo,
    jsonable_fit_summary,
    load_group_fit,
    load_group_indices,
    save_manifest,
    stage_group,
)
from cloudet.project.layout import PHASE_MEASURE, PHASE_REGISTER, phase_dir
from cloudet.project.osfiles import glob_files

__all__ = [
    "Change",
    "DiskGroupRepository",
    "FrozenDict",
    "FrozenList",
    "Group",
    "GroupRepository",
    "GroupSummary",
    "LoadedScan",
    "ProjectModel",
    "ScanDoc",
    "ScanView",
    "entity_list",
    "fingerprint",
    "freeze",
    "thaw",
]


log = logging.getLogger(__name__)

PHASES = (PHASE_REGISTER, PHASE_MEASURE)
ENTITY_KINDS = ("plane", "cylinder", "circle")
FOCUS_KINDS = ("group", *ENTITY_KINDS)


# ---------------------------------------------------------------------------
# Deep freeze / thaw
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

_GROUP_FIELDS = ("id", "name", "indices", "clicked", "coarse_plane", "fit")
# GUI dict keys that are view state, not group content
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
        h.update(json.dumps([self.id, self.name]).encode())
        h.update(self.indices.tobytes())
        for a in (self.clicked, self.coarse_plane):
            h.update(b"-" if a is None else a.tobytes())
        fit = None if self.fit is None else jsonable_fit_summary(thaw(self.fit))
        h.update(json.dumps(fit, sort_keys=True, default=_json_default).encode())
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


# ---------------------------------------------------------------------------
# Repositories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedScan:
    """What a repository read for one scan."""

    groups: tuple[Group, ...] = ()
    unreadable: Mapping[int, str] = field(default_factory=dict)  # id -> reason


class GroupRepository(Protocol):
    def load(self, phase: str, sid: str) -> LoadedScan: ...

    def peek(self, phase: str, sid: str) -> list[GroupSummary]: ...

    def save(self, phase: str, sid: str, groups: Sequence[Group], *, delete: Iterable[int] = ()) -> None:
        """Write ``groups`` (new or changed) and remove the groups ``delete``; leave every other group alone."""


def _dir_signature(groups_dir: Path) -> tuple:
    try:
        return tuple(
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(glob_files(groups_dir, "group_*"))
        )
    except OSError:
        return ()


@dataclass
class DiskGroupRepository:
    """Groups in project folders on disk.

    ``dir_for(phase, sid)`` is the folder holding ``groups/`` (default:
    ``<root>/scans/<id>/`` for Register, ``<root>/measure/<id>/`` for Measure).
    Saving needs ``points_for(sid)`` (the scan's source cloud, to write each
    group's PLY); with ``source_for(sid)`` it also writes ``manifest.json``.

    Which groups are readable, and how a save replaces ``groups/`` all at
    once, is :mod:`cloudet.project.group_files`. Saving writes only the groups
    it is given; groups that could not be read and files cloudet does not
    own are never touched.
    """

    root: Path | None = None
    points_for: Callable[[str], np.ndarray] | None = None
    source_for: Callable[[str], SourceInfo | None] | None = None
    detection_for: Callable[[], Any] | None = None
    dir_for: Callable[[str, str], Path] | None = None
    _peek_cache: dict = field(default_factory=dict, repr=False)

    def folder(self, phase: str, sid: str) -> Path:
        if self.dir_for is not None:
            return Path(self.dir_for(phase, sid))
        if self.root is None:
            raise ValueError("DiskGroupRepository needs root or dir_for")
        return phase_dir(self.root, sid, phase)

    def reserve_group_id(self, phase: str, sid: str, minimum: int) -> int:
        folder = self.folder(phase, sid)
        project = self.root if self.root is not None else folder
        return reserve_number(project, folder / ".next-group-id", minimum)

    def load(self, phase: str, sid: str) -> LoadedScan:
        d = self.folder(phase, sid)
        found, bad = scan_group_files(d, editable=True)
        out = []
        for files in found:
            doc, gid = files.doc, files.gid
            try:
                indices = load_group_indices(d, gid, files=files)
                coarse, clicked = doc.get("coarse_plane"), doc.get("clicked")
                out.append(
                    Group(
                        id=gid,
                        name=str(doc.get("name") or f"G{gid}"),
                        indices=indices,
                        clicked=None if not clicked else np.asarray(clicked, dtype=np.float64),
                        coarse_plane=None if not coarse else np.asarray(coarse, dtype=np.float64),
                        fit=load_group_fit(d, gid, indices, files=files),
                    )
                )
            except Exception as e:  # reading one group: any failure makes it unreadable
                bad[gid] = f"group_{gid:03d}: {type(e).__name__}: {e}"
        warn_unreadable(d, bad)
        return LoadedScan(tuple(out), bad)

    def peek(self, phase: str, sid: str) -> list[GroupSummary]:
        d = self.folder(phase, sid)
        sig = _dir_signature(d / "groups")
        hit = self._peek_cache.get(d)
        if hit is not None and hit[0] == sig:
            return list(hit[1])
        found, bad = scan_group_files(d, editable=True)
        out = [GroupSummary.from_doc(g.doc) for g in found]
        self._peek_cache[d] = (_dir_signature(d / "groups"), tuple(out), dict(bad))
        return out

    def peek_unreadable(self, phase: str, sid: str) -> dict[int, str]:
        """The groups of ``sid`` on disk that cannot be read (id -> why), as :meth:`peek` found them."""
        self.peek(phase, sid)
        return dict(self._peek_cache[self.folder(phase, sid)][2])

    def save(self, phase: str, sid: str, groups: Sequence[Group], *, delete: Iterable[int] = ()) -> None:
        d = self.folder(phase, sid)
        delete = {int(i) for i in delete} - {g.id for g in groups}
        if not groups and not delete:
            return
        points = None
        if groups:
            if self.points_for is None:
                raise RuntimeError("DiskGroupRepository needs points_for to save")
            points = self.points_for(sid)
            for g in groups:
                if len(g.indices) and int(g.indices.max()) >= len(points):
                    raise ValueError(f"{sid}/{g.name}: indices exceed the cloud ({len(points):,} points)")
        detection = self.detection_for() if self.detection_for is not None else None
        # Everything that may fail runs before the swap (reading the source
        # PLY header included); nothing after it can turn a done save into an error.
        source = self.source_for(sid) if self.source_for is not None else None

        def stage(stager) -> None:
            for g in groups:
                stage_group(
                    stager.group(g.id), g.id, g.name,
                    points=points[g.indices],
                    indices=g.indices,
                    coarse_plane=g.coarse_plane,
                    clicked=g.clicked,
                    detection=detection,
                    fit_summary=None if g.fit is None else thaw(g.fit),
                )

        commit_groups(d, stage, replaced={g.id for g in groups} | delete)
        if source is not None and detection is not None:
            try:
                n = len(scan_group_files(d)[0])
                save_manifest(d, source, detection, n_groups=n)
            except Exception as e:  # the groups are saved; the manifest is a summary of them
                log.warning("%s: groups saved, but manifest.json could not be written (%s)", d, e)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Change:
    """What a command (or transaction) changed. Listeners re-query the model."""

    kinds: frozenset[str]  # "opened", "phase", "groups", "view", "saved", "discarded"
    sids: frozenset[str]


Listener = Callable[[Change], None]

_UPDATABLE = frozenset({"name", "indices", "clicked", "coarse_plane", "fit", "extras"})


class ProjectModel:
    """Edit state of all scans, keyed by ``(phase, scan id)``. See module docstring."""

    def __init__(self, repository: GroupRepository, *, phase: str = PHASE_REGISTER):
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        self._repo = repository
        self._phase = phase
        self._open: str | None = None
        self._docs: dict[tuple[str, str], ScanDoc] = {}
        self._listeners: list[Listener] = []
        self._notifying = False
        self._tx_depth = 0
        self._running = False  # a command body is executing
        self._pending_kinds: set[str] = set()
        self._pending_sids: set[str] = set()

    @property
    def repository(self) -> GroupRepository:
        return self._repo

    # -- subscription -------------------------------------------------------

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    # -- queries (never write) ---------------------------------------------

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def open_sid(self) -> str | None:
        return self._open

    def is_loaded(self, sid: str, *, phase: str | None = None) -> bool:
        return (phase or self._phase, sid) in self._docs

    def doc(self, sid: str | None = None, *, phase: str | None = None) -> ScanDoc | None:
        """The loaded doc of ``sid`` (default: open scan), or None if unread."""
        sid = self._open if sid is None else sid
        if sid is None:
            return None
        return self._docs.get((phase or self._phase, sid))

    def unreadable(self, sid: str, *, phase: str | None = None) -> dict[int, str]:
        """The groups of ``sid`` that cannot be read (id -> why): the loaded doc's, else what the repository
        finds ({} for a repository that cannot say)."""
        ph = phase or self._phase
        d = self._docs.get((ph, sid))
        if d is not None:
            return dict(d.unreadable)
        peek = getattr(self._repo, "peek_unreadable", None)
        return {} if peek is None else peek(ph, sid)

    def groups(self, sid: str | None = None) -> tuple[Group, ...]:
        """Groups of a loaded scan (default: the open one); () if unread."""
        d = self.doc(sid)
        return () if d is None else d.groups

    def loaded_groups(self, sid: str) -> tuple[Group, ...]:
        """Groups of ``sid`` in the current phase, read from the repository first if unread (no edit)."""
        return self._require(sid).groups

    def summaries(self, sid: str, *, phase: str | None = None) -> tuple[GroupSummary, ...]:
        """Preview of ``sid``: its edit state if loaded, else what the repository holds."""
        ph = phase or self._phase
        d = self._docs.get((ph, sid))
        if d is not None:
            return tuple(GroupSummary.of(g) for g in d.groups)
        return tuple(sorted(self._repo.peek(ph, sid), key=lambda s: s.id))

    def group(self, gid: int, sid: str | None = None) -> Group:
        for g in self.groups(sid):
            if g.id == gid:
                return g
        raise KeyError(f"no group {gid}")

    def view(self, sid: str | None = None) -> ScanView:
        d = self.doc(sid)
        return ScanView() if d is None else d.view

    @property
    def active_group_id(self) -> int | None:
        return self.view().active_group_id

    def is_dirty(self, sid: str | None = None, *, phase: str | None = None) -> bool:
        d = self.doc(sid, phase=phase)
        return d is not None and d.dirty

    def dirty_sids(self, *, phase: str | None = None) -> list[str]:
        ph = phase or self._phase
        return sorted(sid for (p, sid), d in self._docs.items() if p == ph and d.dirty)

    # -- commands -----------------------------------------------------------

    def open_scan(self, sid: str) -> None:
        with self._command():
            self._require(sid)
            self._open = sid
            self._touch("opened", sid)

    def close_scan(self) -> None:
        """No scan open. Its edits stay in the model."""
        with self._command():
            if self._open is not None:
                self._touch("opened", self._open)
            self._open = None

    def set_phase(self, phase: str) -> None:
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        with self._command():
            if phase == self._phase:
                return
            self._phase = phase
            if self._open is not None:
                self._require(self._open)
                self._touch("phase", self._open)
            else:
                self._pending_kinds.add("phase")

    def add_group(
        self,
        indices,
        *,
        name: str | None = None,
        clicked=None,
        coarse_plane=None,
        fit: Mapping | None = None,
        extras: Mapping | None = None,
        sid: str | None = None,
    ) -> int:
        """Append a new group, make it active and return its id (ids are never reused)."""
        with self._command():
            sid, d = self._target(sid)
            gid = d.next_group_id
            if isinstance(self._repo, DiskGroupRepository):
                gid = self._repo.reserve_group_id(self._phase, sid, gid)
            g = Group(
                id=gid,
                name=f"G{gid}" if name is None else name,
                indices=indices,
                clicked=clicked,
                coarse_plane=coarse_plane,
                fit=fit,
                extras=extras or {},
            )
            view = replace(d.view, active_group_id=gid, focus="group")
            self._put(sid, d.evolve(groups=(*d.groups, g), view=view), "groups")
            return gid

    def update_group(self, gid: int, *, sid: str | None = None, **changes) -> None:
        """Replace fields of one group (``name``, ``indices``, ``clicked``, ``coarse_plane``, ``fit``, ``extras``)."""
        bad = set(changes) - _UPDATABLE
        if bad:
            raise TypeError(f"cannot update {sorted(bad)}")
        with self._command():
            sid, d = self._target(sid)
            new = replace(d.group(gid), **changes)
            self._put(sid, d.evolve(groups=[new if g.id == gid else g for g in d.groups]), "groups")

    def delete_groups(self, gids, *, sid: str | None = None) -> None:
        """Delete groups; if the active one goes, the lowest remaining id becomes active."""
        gids = {int(g) for g in gids}
        with self._command():
            sid, d = self._target(sid)
            missing = gids - set(d.ids)
            if missing:
                raise KeyError(f"no groups {sorted(missing)}")
            if not gids:
                return
            view = d.view
            if view.active_group_id in gids:
                view = replace(view, active_group_id=None, focus="group")
            self._put(sid, d.evolve(groups=[g for g in d.groups if g.id not in gids], view=view), "groups")

    def select(self, gid: int, kind: str = "group", index: int | None = None, *, sid: str | None = None) -> None:
        """Make ``gid`` active and focus a row of it (``group`` or one of its entities).

        Selecting the group row resets the current plane to the first one.
        """
        if kind not in FOCUS_KINDS:
            raise ValueError(f"unknown focus kind {kind!r}")
        with self._command():
            sid, d = self._target(sid)
            g = d.group(gid)
            view = replace(d.view, active_group_id=g.id, focus=kind)
            if kind == "group":
                view = replace(view, plane_index=-1)
            elif index is not None:
                if g.entity(kind, index) is None:
                    raise IndexError(f"group {gid} has no {kind} {index}")
                view = replace(view, **{f"{kind}_index": int(index)})
            self._put(sid, d.evolve(view=view), "view")

    def set_active(self, gid: int, *, sid: str | None = None) -> None:
        """Make ``gid`` active, keeping the focus kind where it still applies."""
        with self._command():
            sid, d = self._target(sid)
            d.group(gid)
            self._put(sid, d.evolve(view=replace(d.view, active_group_id=int(gid))), "view")

    def set_hidden(self, gids, hidden: bool = True, *, sid: str | None = None) -> None:
        gids = {int(g) for g in gids}
        with self._command():
            sid, d = self._target(sid)
            missing = gids - set(d.ids)
            if missing:
                raise KeyError(f"no groups {sorted(missing)}")
            h = d.view.hidden | gids if hidden else d.view.hidden - gids
            self._put(sid, d.evolve(view=replace(d.view, hidden=frozenset(h))), "view")

    def save(self, sid: str | None = None, *, phase: str | None = None) -> bool:
        """Write ``sid`` (default: open scan) if dirty. Returns whether it wrote."""
        self._no_tx("save")
        ph = phase or self._phase
        partial: PartialCommit | None = None
        with self._command():
            sid = self._sid(sid)
            d = self._docs.get((ph, sid))
            if d is None or not d.dirty:
                return False
            disk = {g.id: g.digest for g in d.groups}
            try:
                self._repo.save(ph, sid, d.changed_groups(), delete=d.deleted_ids())
            except PartialCommit as e:
                # what reached the disk is saved (kept, not rolled back with the
                # command): the next save writes only the rest
                partial = e
                disk = dict(d.disk)
                disk.update({g.id: g.digest for g in d.changed_groups() if g.id in e.committed})
                for gid in e.deleted:
                    disk.pop(gid, None)
            self._docs[(ph, sid)] = ScanDoc.make(
                d.groups,
                disk=disk,
                view=d.view,
                next_group_id=d.next_group_id,
                unreadable=d.unreadable,
            )
            self._touch("saved", sid)
        if partial is not None:
            raise partial
        return True

    def save_all(self, *, phase: str | None = None) -> list[str]:
        """Save every dirty scan of ``phase`` (default: current); returns the saved ids.

        Scans saved before a failure stay saved; the error propagates.
        """
        return [sid for sid in self.dirty_sids(phase=phase) if self.save(sid, phase=phase)]

    def discard(self, sid: str | None = None, *, phase: str | None = None) -> None:
        """Drop edits of ``sid``. A closed scan becomes unread; the open scan reloads."""
        self._no_tx("discard")
        ph = phase or self._phase
        with self._command():
            sid = self._sid(sid)
            self._docs.pop((ph, sid), None)
            if sid == self._open and ph == self._phase:
                self._require(sid)
            self._touch("discarded", sid)

    def discard_all(self, *, phase: str | None = None) -> list[str]:
        dropped = self.dirty_sids(phase=phase)
        for sid in dropped:
            self.discard(sid, phase=phase)
        return dropped

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group commands: one notification at the end; on error, roll everything back."""
        with self._command(body=False):
            yield

    # -- internals ----------------------------------------------------------

    @contextmanager
    def _command(self, *, body: bool = True) -> Iterator[None]:
        """Run one command (``body``) or a transaction's block.

        Commands run one at a time: a command issued while another command's
        body runs (e.g. from an event loop pumped while ``save`` reads a
        cloud) raises, so it can neither be lost under the outer command's
        result nor rolled back with it. Commands nest only directly inside
        :meth:`transaction`.
        """
        if self._notifying:
            raise RuntimeError("model command issued from a change notification")
        if self._running:
            raise RuntimeError("model command issued while another command is running")
        outer = self._tx_depth == 0
        snapshot = (dict(self._docs), self._phase, self._open) if outer else None
        self._tx_depth += 1
        self._running = body
        try:
            yield
        except BaseException:
            if outer:
                self._docs, self._phase, self._open = snapshot
                self._pending_kinds.clear()
                self._pending_sids.clear()
            raise
        finally:
            self._running = False
            self._tx_depth -= 1
        if outer:
            self._flush()

    def _no_tx(self, what: str) -> None:
        if self._tx_depth:
            raise RuntimeError(f"{what} writes to disk and cannot run inside a transaction")

    def _flush(self) -> None:
        if not self._pending_kinds:
            return
        change = Change(frozenset(self._pending_kinds), frozenset(self._pending_sids))
        self._pending_kinds.clear()
        self._pending_sids.clear()
        self._notifying = True
        try:
            for fn in list(self._listeners):
                fn(change)
        finally:
            self._notifying = False

    def _touch(self, kind: str, sid: str) -> None:
        self._pending_kinds.add(kind)
        self._pending_sids.add(sid)

    def _sid(self, sid: str | None) -> str:
        sid = self._open if sid is None else sid
        if sid is None:
            raise RuntimeError("no scan is open")
        return sid

    def _require(self, sid: str) -> ScanDoc:
        """Loaded doc of ``sid`` in the current phase, reading the repository if unread."""
        key = (self._phase, sid)
        d = self._docs.get(key)
        if d is None:
            d = ScanDoc.loaded(self._repo.load(self._phase, sid))
            self._docs[key] = d
        return d

    def _target(self, sid: str | None) -> tuple[str, ScanDoc]:
        sid = self._sid(sid)
        return sid, self._require(sid)

    def _put(self, sid: str, d: ScanDoc, kind: str) -> None:
        self._docs[(self._phase, sid)] = d
        self._touch(kind, sid)
