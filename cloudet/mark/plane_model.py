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
        self._repository = repository
        self._active_scan_id: str | None = None
        self._documents: dict[str, ScanDoc] = {}
        self._listeners: list[Listener] = []
        self._delivering_changes = False
        self._transaction_depth = 0
        self._command_running = False
        self._pending_kinds: set[str] = set()
        self._pending_scan_ids: set[str] = set()

    # -- subscription -------------------------------------------------------

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        """Listen for committed edits and return a function that unsubscribes."""
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    # -- queries (never write) ---------------------------------------------

    @property
    def open_sid(self) -> str | None:
        """Return the scan currently open for editing."""
        return self._active_scan_id

    def doc(self, sid: str | None = None) -> ScanDoc | None:
        """Return the loaded document for the specified scan or the open scan."""
        scan_id = self._active_scan_id if sid is None else sid
        if scan_id is None:
            return None
        return self._documents.get(scan_id)

    def edited_scans(self) -> dict[str, ScanDoc]:
        """Return the currently loaded immutable document snapshots."""
        return dict(self._documents)

    def unreadable(self, sid: str) -> dict[int, str]:
        """The planes of ``sid`` that cannot be read (id -> why): the loaded doc's, else what the repository
        finds ({} for a repository that cannot say)."""
        document = self._documents.get(sid)
        if document is not None:
            return dict(document.unreadable)
        peek = getattr(self._repository, "peek_unreadable", None)
        return {} if peek is None else peek(sid)

    def planes(self, sid: str | None = None) -> tuple[PlaneRegion, ...]:
        """Planes of a loaded scan (default: the open one); () if unread."""
        document = self.doc(sid)
        return () if document is None else document.planes

    def summaries(self, sid: str) -> tuple[PlaneSummary, ...]:
        """Preview of ``sid``: its edit state if loaded, else what the repository holds."""
        document = self._documents.get(sid)
        if document is not None:
            return tuple(PlaneSummary.of(plane) for plane in document.planes)
        return tuple(sorted(self._repository.peek(sid), key=lambda summary: summary.id))

    def plane(self, gid: int, sid: str | None = None) -> PlaneRegion:
        """Look up a plane in the loaded scan by its ID."""
        for plane in self.planes(sid):
            if plane.id == gid:
                return plane
        raise KeyError(f"no plane {gid}")

    def view(self, sid: str | None = None) -> ScanView:
        """Return the scan’s current selection and visibility."""
        document = self.doc(sid)
        return ScanView() if document is None else document.view

    def is_dirty(self, sid: str | None = None) -> bool:
        """Tell whether a loaded scan has unsaved plane edits."""
        document = self.doc(sid)
        return document is not None and document.dirty

    def dirty_sids(self) -> list[str]:
        """List the loaded scans with unsaved plane edits."""
        return sorted(scan_id for scan_id, document in self._documents.items() if document.dirty)

    # -- commands -----------------------------------------------------------

    def open_scan(self, sid: str) -> None:
        """Load a scan for editing and notify listeners after it is active."""
        with self._command():
            self._load_scan_document(sid)
            self._active_scan_id = sid
            self._note_change("opened", sid)

    def load_planes_for_edit(self, scan_id: str) -> tuple[PlaneRegion, ...]:
        """Read a scan's editable planes without making it active."""
        with self._command():
            return self._load_scan_document(scan_id).planes

    def use_point_source(self, source: CloudSource) -> None:
        """Bind the open scan's vertex indices to the file that was read."""
        with self._command():
            scan_id, document = self._editable_scan(None)
            if document.point_source is not None and document.point_source != source and (document.planes or document.dirty):
                raise OSError(f"{scan_id}: the scan points changed after they were opened.")
            self._documents[scan_id] = replace(document, point_source=source)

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
            scan_id, document = self._editable_scan(sid)
            plane_id = document.next_plane_id
            if isinstance(self._repository, DiskPlaneRepository):
                plane_id = self._repository.reserve_plane_id(scan_id, plane_id)
            plane = PlaneRegion(
                id=plane_id,
                name=f"p{plane_id}" if name is None else name,
                indices=indices,
                clicked=clicked,
                coarse_plane=coarse_plane,
                fit=fit,
                extras=extras or {},
            )
            view = replace(document.view, active_plane_id=plane_id, focus="plane", selected_planes=frozenset({plane_id}))
            self._adopt_document(scan_id, document.evolve(planes=(*document.planes, plane), view=view), "planes")
            return plane_id

    def update_plane(self, gid: int, *, sid: str | None = None, **changes) -> None:
        """Replace fields of one plane (``name``, ``indices``, ``clicked``, ``coarse_plane``, ``fit``, ``extras``)."""
        bad = set(changes) - _UPDATABLE
        if bad:
            raise TypeError(f"cannot update {sorted(bad)}")
        with self._command():
            scan_id, document = self._editable_scan(sid)
            updated_plane = replace(document.plane(gid), **changes)
            planes = [updated_plane if plane.id == gid else plane for plane in document.planes]
            self._adopt_document(scan_id, document.evolve(planes=planes), "planes")

    def delete_planes(self, gids, *, sid: str | None = None) -> None:
        """Delete planes; if the active one goes, the lowest remaining id becomes active."""
        plane_ids = {int(plane_id) for plane_id in gids}
        with self._command():
            scan_id, document = self._editable_scan(sid)
            missing = plane_ids - set(document.ids)
            if missing:
                raise KeyError(f"no planes {sorted(missing)}")
            if not plane_ids:
                return
            view = document.view
            if view.active_plane_id in plane_ids:
                view = replace(view, active_plane_id=None, focus="plane")
            planes = [plane for plane in document.planes if plane.id not in plane_ids]
            self._adopt_document(scan_id, document.evolve(planes=planes, view=view), "planes")

    def replace_planes(self, removed, replacements, *, sid: str | None = None) -> None:
        """Replace a set of planes, including restoring their original identifiers."""
        removed = frozenset(removed)
        with self._command():
            scan_id, document = self._editable_scan(sid)
            missing = removed - set(document.ids)
            if missing:
                raise KeyError(f"no planes {sorted(missing)}")
            remaining = tuple(plane for plane in document.planes if plane.id not in removed)
            updated = document.evolve(planes=(*remaining, *replacements))
            self._adopt_document(scan_id, updated, "planes")

    def select(self, gid: int, kind: str = "plane", index: int | None = None, *, sid: str | None = None,
               circle_indices=None) -> None:
        """Select a plane or its circles, with one circle active for editing."""
        if kind not in FOCUS_KINDS:
            raise ValueError(f"unknown focus kind {kind!r}")
        with self._command():
            scan_id, document = self._editable_scan(sid)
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
                self._adopt_document(scan_id, document.evolve(view=view), "view")

    def select_planes(self, gids, active=None, *, sid: str | None = None) -> None:
        """Select any set of planes, with one plane active for the face map."""
        selected = frozenset(gids)
        with self._command():
            scan_id, document = self._editable_scan(sid)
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
                self._adopt_document(scan_id, document.evolve(view=view), "view")

    def set_active(self, gid: int, *, sid: str | None = None) -> None:
        """Make ``gid`` active, keeping the focus kind where it still applies."""
        with self._command():
            scan_id, document = self._editable_scan(sid)
            document.plane(gid)
            selected = document.view.selected_planes if gid in document.view.selected_planes else frozenset({gid})
            circles = document.view.selected_circles if gid == document.view.active_plane_id else frozenset()
            view = replace(document.view, active_plane_id=int(gid), selected_planes=selected, selected_circles=circles)
            self._adopt_document(scan_id, document.evolve(view=view), "view")

    def set_hidden(self, gids, hidden: bool = True, *, sid: str | None = None) -> None:
        """Record which planes are shown in the scan view."""
        plane_ids = {int(plane_id) for plane_id in gids}
        with self._command():
            scan_id, document = self._editable_scan(sid)
            missing = plane_ids - set(document.ids)
            if missing:
                raise KeyError(f"no planes {sorted(missing)}")
            hidden_planes = document.view.hidden | plane_ids if hidden else document.view.hidden - plane_ids
            view = replace(document.view, hidden=frozenset(hidden_planes))
            self._adopt_document(scan_id, document.evolve(view=view), "view")

    def save(self, sid: str | None = None) -> bool:
        """Write ``sid`` (default: open scan) if dirty. Returns whether it wrote."""
        self._require_no_transaction("save")
        partial: PartialCommit | None = None
        with self._command():
            scan_id = self._resolve_scan_id(sid)
            document = self._documents.get(scan_id)
            if document is None or not document.dirty:
                return False
            saved_digests = {plane.id: plane.digest for plane in document.planes}
            try:
                self._repository.save(scan_id, document.changed_planes(), delete=document.deleted_ids())
            except PartialCommit as error:
                # Retain the planes already written so a retry handles only the rest.
                partial = error
                saved_digests = dict(document.disk)
                saved_digests.update({
                    plane.id: plane.digest for plane in document.changed_planes() if plane.id in error.committed
                })
                for plane_id in error.deleted:
                    saved_digests.pop(plane_id, None)
            self._documents[scan_id] = ScanDoc.make(
                document.planes,
                disk=saved_digests,
                view=document.view,
                next_plane_id=document.next_plane_id,
                unreadable=document.unreadable,
                point_source=document.point_source,
            )
            self._note_change("saved", scan_id)
        if partial is not None:
            raise partial
        return True

    def discard(self, sid: str | None = None) -> None:
        """Drop edits of ``sid``. A closed scan becomes unread; the open scan reloads."""
        self._require_no_transaction("discard")
        with self._command():
            scan_id = self._resolve_scan_id(sid)
            discarded = self._documents.pop(scan_id, None)
            if scan_id == self._active_scan_id:
                restored = self._load_scan_document(scan_id)
                if discarded is not None:
                    self._documents[scan_id] = replace(restored, point_source=discarded.point_source)
            self._note_change("discarded", scan_id)

    def discard_all(self) -> list[str]:
        """Revert every dirty scan and return their IDs."""
        dropped = self.dirty_sids()
        for scan_id in dropped:
            self.discard(scan_id)
        return dropped

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Batch commands: one notification at the end; on error, roll everything back."""
        with self._command(execute_body=False):
            yield

    # -- internals ----------------------------------------------------------

    @contextmanager
    def _command(self, *, execute_body: bool = True) -> Iterator[None]:
        """Run one command or open a transaction that can contain commands.

        Commands run one at a time: a command issued while another command's
        body runs (e.g. from an event loop pumped while ``save`` reads a
        cloud) raises, so it can neither be lost under the outer command's
        result nor rolled back with it. Commands nest only directly inside
        :meth:`transaction`.
        """
        if self._delivering_changes:
            raise RuntimeError("model command issued from a change notification")
        if self._command_running:
            raise RuntimeError("model command issued while another command is running")
        starts_transaction = self._transaction_depth == 0
        document_snapshot = (dict(self._documents), self._active_scan_id) if starts_transaction else None
        self._transaction_depth += 1
        self._command_running = execute_body
        try:
            yield
        except BaseException:
            if starts_transaction:
                self._documents, self._active_scan_id = document_snapshot
                self._pending_kinds.clear()
                self._pending_scan_ids.clear()
            raise
        finally:
            self._command_running = False
            self._transaction_depth -= 1
        if starts_transaction:
            self._notify_listeners()

    def _require_no_transaction(self, operation: str) -> None:
        if self._transaction_depth:
            raise RuntimeError(f"{operation} writes to disk and cannot run inside a transaction")

    def _notify_listeners(self) -> None:
        if not self._pending_kinds:
            return
        change = Change(frozenset(self._pending_kinds), frozenset(self._pending_scan_ids))
        self._pending_kinds.clear()
        self._pending_scan_ids.clear()
        self._delivering_changes = True
        try:
            for listener in list(self._listeners):
                listener(change)
        finally:
            self._delivering_changes = False

    def _note_change(self, kind: str, scan_id: str) -> None:
        self._pending_kinds.add(kind)
        self._pending_scan_ids.add(scan_id)

    def _resolve_scan_id(self, scan_id: str | None) -> str:
        scan_id = self._active_scan_id if scan_id is None else scan_id
        if scan_id is None:
            raise RuntimeError("no scan is open")
        return scan_id

    def _load_scan_document(self, scan_id: str) -> ScanDoc:
        """Read a scan into the edit session if it is not already loaded."""
        document = self._documents.get(scan_id)
        if document is None:
            document = ScanDoc.loaded(self._repository.load(scan_id))
            self._documents[scan_id] = document
        return document

    def _editable_scan(self, scan_id: str | None) -> tuple[str, ScanDoc]:
        scan_id = self._resolve_scan_id(scan_id)
        return scan_id, self._load_scan_document(scan_id)

    def _adopt_document(self, scan_id: str, document: ScanDoc, kind: str) -> None:
        self._documents[scan_id] = document
        self._note_change(kind, scan_id)
