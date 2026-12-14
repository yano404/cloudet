"""Single source of truth for scan edit state (Qt-free).

State ownership and update contract:

- Edit state lives only in :class:`ProjectModel`. The open scan and closed
  scans share one representation (:class:`ScanDoc`).
- Values are immutable. :class:`PlaneRegion`, :class:`ScanView` and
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


from cloudet.data.cloud_identity import CloudSource
from cloudet.data.mark_planes.files import PartialCommit

__all__ = [
    "Change",
    "DiskPlaneRepository",
    "FrozenDict",
    "FrozenList",
    "PlaneRegion",
    "PlaneRepository",
    "PlaneSummary",
    "LoadedScan",
    "ProjectModel",
    "ScanDoc",
    "ScanView",
    "entity_list",
    "fingerprint",
    "freeze",
    "thaw",
]


from cloudet.mark.plane_repository import DiskPlaneRepository, PlaneRepository
from cloudet.mark.plane_state import (
    FOCUS_KINDS,
    FrozenDict,
    FrozenList,
    PlaneRegion,
    PlaneSummary,
    LoadedScan,
    ScanDoc,
    ScanView,
    entity_indices,
    entity_list,
    fingerprint,
    freeze,
    thaw,
)


@dataclass(frozen=True)
class Change:
    """What a command (or transaction) changed. Listeners re-query the model."""

    kinds: frozenset[str]  # "opened", "planes", "view", "saved", "discarded"
    sids: frozenset[str]


Listener = Callable[[Change], None]

_UPDATABLE = frozenset({"name", "indices", "clicked", "coarse_plane", "fit", "extras"})


class ProjectModel:
    """Edit state of all scans, keyed by scan ID. See module docstring."""

    def __init__(self, repository: PlaneRepository):
        self._repo = repository
        self._open: str | None = None
        self._docs: dict[str, ScanDoc] = {}
        self._listeners: list[Listener] = []
        self._notifying = False
        self._tx_depth = 0
        self._running = False  # a command body is executing
        self._pending_kinds: set[str] = set()
        self._pending_sids: set[str] = set()

    # -- subscription -------------------------------------------------------

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    # -- queries (never write) ---------------------------------------------

    @property
    def open_sid(self) -> str | None:
        return self._open

    def doc(self, sid: str | None = None) -> ScanDoc | None:
        """The loaded doc of ``sid`` (default: open scan), or None if unread."""
        sid = self._open if sid is None else sid
        if sid is None:
            return None
        return self._docs.get(sid)

    def unreadable(self, sid: str) -> dict[int, str]:
        """The planes of ``sid`` that cannot be read (id -> why): the loaded doc's, else what the repository
        finds ({} for a repository that cannot say)."""
        d = self._docs.get(sid)
        if d is not None:
            return dict(d.unreadable)
        peek = getattr(self._repo, "peek_unreadable", None)
        return {} if peek is None else peek(sid)

    def planes(self, sid: str | None = None) -> tuple[PlaneRegion, ...]:
        """Planes of a loaded scan (default: the open one); () if unread."""
        d = self.doc(sid)
        return () if d is None else d.planes

    def summaries(self, sid: str) -> tuple[PlaneSummary, ...]:
        """Preview of ``sid``: its edit state if loaded, else what the repository holds."""
        d = self._docs.get(sid)
        if d is not None:
            return tuple(PlaneSummary.of(g) for g in d.planes)
        return tuple(sorted(self._repo.peek(sid), key=lambda s: s.id))

    def plane(self, gid: int, sid: str | None = None) -> PlaneRegion:
        for g in self.planes(sid):
            if g.id == gid:
                return g
        raise KeyError(f"no plane {gid}")

    def view(self, sid: str | None = None) -> ScanView:
        d = self.doc(sid)
        return ScanView() if d is None else d.view

    def is_dirty(self, sid: str | None = None) -> bool:
        d = self.doc(sid)
        return d is not None and d.dirty

    def dirty_sids(self) -> list[str]:
        return sorted(sid for sid, doc in self._docs.items() if doc.dirty)

    # -- commands -----------------------------------------------------------

    def open_scan(self, sid: str) -> None:
        with self._command():
            self._require(sid)
            self._open = sid
            self._touch("opened", sid)

    def use_point_source(self, source: CloudSource) -> None:
        """Bind the open scan's vertex indices to the file that was read."""
        with self._command():
            scan, document = self._target(None)
            if document.point_source is not None and document.point_source != source and (document.planes or document.dirty):
                raise OSError(f"{scan}: the scan points changed after they were opened.")
            self._docs[scan] = replace(document, point_source=source)

    def check_point_source(self, sid: str) -> None:
        """Check that the file behind the scan's plane indices is still current."""
        document = self.doc(sid)
        source = document.point_source if document is not None else None
        if source is not None and not source.matches_point_file():
            raise OSError(f"{sid}: the scan points changed after they were opened.")

    def add_plane(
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
        """Append a new plane, make it active and return its id (ids are never reused)."""
        with self._command():
            sid, d = self._target(sid)
            gid = d.next_plane_id
            if isinstance(self._repo, DiskPlaneRepository):
                gid = self._repo.reserve_plane_id(sid, gid)
            g = PlaneRegion(
                id=gid,
                name=f"p{gid}" if name is None else name,
                indices=indices,
                clicked=clicked,
                coarse_plane=coarse_plane,
                fit=fit,
                extras=extras or {},
            )
            view = replace(d.view, active_plane_id=gid, focus="plane", selected_planes=frozenset({gid}))
            self._put(sid, d.evolve(planes=(*d.planes, g), view=view), "planes")
            return gid

    def update_plane(self, gid: int, *, sid: str | None = None, **changes) -> None:
        """Replace fields of one plane (``name``, ``indices``, ``clicked``, ``coarse_plane``, ``fit``, ``extras``)."""
        bad = set(changes) - _UPDATABLE
        if bad:
            raise TypeError(f"cannot update {sorted(bad)}")
        with self._command():
            sid, d = self._target(sid)
            new = replace(d.plane(gid), **changes)
            self._put(sid, d.evolve(planes=[new if g.id == gid else g for g in d.planes]), "planes")

    def delete_planes(self, gids, *, sid: str | None = None) -> None:
        """Delete planes; if the active one goes, the lowest remaining id becomes active."""
        gids = {int(g) for g in gids}
        with self._command():
            sid, d = self._target(sid)
            missing = gids - set(d.ids)
            if missing:
                raise KeyError(f"no planes {sorted(missing)}")
            if not gids:
                return
            view = d.view
            if view.active_plane_id in gids:
                view = replace(view, active_plane_id=None, focus="plane")
            self._put(sid, d.evolve(planes=[g for g in d.planes if g.id not in gids], view=view), "planes")

    def replace_planes(self, removed, replacements, *, sid: str | None = None) -> None:
        """Replace a set of planes, including restoring their original identifiers."""
        removed = frozenset(removed)
        with self._command():
            sid, document = self._target(sid)
            missing = removed - set(document.ids)
            if missing:
                raise KeyError(f"no planes {sorted(missing)}")
            remaining = tuple(plane for plane in document.planes if plane.id not in removed)
            updated = document.evolve(planes=(*remaining, *replacements))
            self._put(sid, updated, "planes")

    def select(self, gid: int, kind: str = "plane", index: int | None = None, *, sid: str | None = None,
               circle_indices=None) -> None:
        """Select a plane or its circles, with one circle active for editing."""
        if kind not in FOCUS_KINDS:
            raise ValueError(f"unknown focus kind {kind!r}")
        with self._command():
            scan, document = self._target(sid)
            plane = document.plane(gid)
            previous = document.view
            view = replace(previous, active_plane_id=plane.id, focus=kind, selected_planes=frozenset({plane.id}),
                           selected_circles=previous.selected_circles if previous.active_plane_id == gid else frozenset())
            if kind == "circle" and index is not None:
                selected = frozenset(circle_indices or ()) | {int(index)}
                missing = selected.difference(entity_indices(plane.fit, kind))
                if missing:
                    raise IndexError(f"plane {gid} has no {kind} {min(missing)}")
                view = replace(view, circle_index=int(index), selected_circles=selected)
            if view != previous:
                self._put(scan, document.evolve(view=view), "view")

    def select_planes(self, gids, active=None, *, sid: str | None = None) -> None:
        """Select any set of planes, with one plane active for the face map."""
        selected = frozenset(gids)
        with self._command():
            sid, document = self._target(sid)
            unknown = selected - set(document.ids)
            if unknown:
                raise KeyError(f"no planes {sorted(unknown)}")
            if active not in selected:
                active = document.view.active_plane_id
                if selected and active not in selected:
                    active = min(selected)
            focus = "plane" if selected else document.view.focus
            view = replace(document.view, active_plane_id=active, focus=focus, selected_planes=selected)
            if view != document.view:
                self._put(sid, document.evolve(view=view), "view")

    def set_active(self, gid: int, *, sid: str | None = None) -> None:
        """Make ``gid`` active, keeping the focus kind where it still applies."""
        with self._command():
            sid, d = self._target(sid)
            d.plane(gid)
            selected = d.view.selected_planes if gid in d.view.selected_planes else frozenset({gid})
            circles = d.view.selected_circles if gid == d.view.active_plane_id else frozenset()
            self._put(sid, d.evolve(view=replace(d.view, active_plane_id=int(gid), selected_planes=selected,
                                                selected_circles=circles)), "view")

    def set_hidden(self, gids, hidden: bool = True, *, sid: str | None = None) -> None:
        gids = {int(g) for g in gids}
        with self._command():
            sid, d = self._target(sid)
            missing = gids - set(d.ids)
            if missing:
                raise KeyError(f"no planes {sorted(missing)}")
            h = d.view.hidden | gids if hidden else d.view.hidden - gids
            self._put(sid, d.evolve(view=replace(d.view, hidden=frozenset(h))), "view")

    def save(self, sid: str | None = None) -> bool:
        """Write ``sid`` (default: open scan) if dirty. Returns whether it wrote."""
        self._no_tx("save")
        partial: PartialCommit | None = None
        with self._command():
            sid = self._sid(sid)
            d = self._docs.get(sid)
            if d is None or not d.dirty:
                return False
            disk = {g.id: g.digest for g in d.planes}
            try:
                self._repo.save(sid, d.changed_planes(), delete=d.deleted_ids())
            except PartialCommit as e:
                # what reached the disk is saved (kept, not rolled back with the
                # command): the next save writes only the rest
                partial = e
                disk = dict(d.disk)
                disk.update({g.id: g.digest for g in d.changed_planes() if g.id in e.committed})
                for gid in e.deleted:
                    disk.pop(gid, None)
            self._docs[sid] = ScanDoc.make(
                d.planes,
                disk=disk,
                view=d.view,
                next_plane_id=d.next_plane_id,
                unreadable=d.unreadable,
                point_source=d.point_source,
            )
            self._touch("saved", sid)
        if partial is not None:
            raise partial
        return True

    def discard(self, sid: str | None = None) -> None:
        """Drop edits of ``sid``. A closed scan becomes unread; the open scan reloads."""
        self._no_tx("discard")
        with self._command():
            sid = self._sid(sid)
            discarded = self._docs.pop(sid, None)
            if sid == self._open:
                restored = self._require(sid)
                if discarded is not None:
                    self._docs[sid] = replace(restored, point_source=discarded.point_source)
            self._touch("discarded", sid)

    def discard_all(self) -> list[str]:
        dropped = self.dirty_sids()
        for sid in dropped:
            self.discard(sid)
        return dropped

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Batch commands: one notification at the end; on error, roll everything back."""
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
        snapshot = (dict(self._docs), self._open) if outer else None
        self._tx_depth += 1
        self._running = body
        try:
            yield
        except BaseException:
            if outer:
                self._docs, self._open = snapshot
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
        """Loaded doc of ``sid``, reading the repository if unread."""
        d = self._docs.get(sid)
        if d is None:
            d = ScanDoc.loaded(self._repo.load(sid))
            self._docs[sid] = d
        return d

    def _target(self, sid: str | None) -> tuple[str, ScanDoc]:
        sid = self._sid(sid)
        return sid, self._require(sid)

    def _put(self, sid: str, d: ScanDoc, kind: str) -> None:
        self._docs[sid] = d
        self._touch(kind, sid)
