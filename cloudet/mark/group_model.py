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

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace


from cloudet.data.group_files import PartialCommit, commit_groups
from cloudet.data.store import save_manifest
from cloudet.data.layout import PHASE_REGISTER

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


# Deep freeze / thaw


# Values

# GUI dict keys that are view state, not group content


# Repositories


# Model


from cloudet.mark.group_repository import DiskGroupRepository, GroupRepository
from cloudet.mark.group_state import (
    FOCUS_KINDS,
    FrozenDict,
    FrozenList,
    Group,
    GroupSummary,
    LoadedScan,
    PHASES,
    ScanDoc,
    ScanView,
    entity_indices,
    entity_list,
    fingerprint,
    freeze,
    log,
    thaw,
)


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
