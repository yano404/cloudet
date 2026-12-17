"""The project, its active document, and the selections used by workspaces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from cloudet.data.input_versions import input_versions
from cloudet.data.scans import ScanSet
from cloudet.data.settings import CloudetSettings
from cloudet.mark.plane_model import ProjectModel
from cloudet.gui.project_catalogue import ProjectCatalogue
from cloudet.gui.project_selection import (
    CircleKey, FaceInputKey, FaceKey, ObjectKey, ObservationKey, OverlapKey, PhotoPointKey, PlaneKey,
    POSITION_TYPES, PositionKey, ProjectSelection,
)
from cloudet.register.precheck import PreCheck
from cloudet.register.results import RegistrationResult
from cloudet.surfaces.mark_guides import MarkGuideCache


@dataclass(frozen=True)
class PendingAdjustment:
    """The unsaved adjustment, its displayed document and the input versions it used."""

    result: RegistrationResult
    document: dict
    versions: dict
    record_versions: tuple
    inputs_changed: bool = False


@dataclass(frozen=True)
class NetworkCheck:
    """Record the Pre-check result, its input versions and any reason it is unavailable."""

    result: PreCheck | None = None
    previous: PreCheck | None = None
    versions: tuple | None = None
    checking: bool = False
    problem: str = ""


@dataclass(frozen=True)
class ReadProblem:
    """A saved record whose reader cannot currently adopt it."""

    record: str
    detail: str
    original: str
    blocks_adjust: bool


@dataclass(frozen=True)
class SolutionNotice:
    """Measure's current information about adopting a different solution."""

    message: str
    can_retry: bool = False


@dataclass(frozen=True)
class DiagnosticNotice:
    """The diagnostic displayed in a pane and why it describes an older selection."""

    description: str
    stale_reason: str = ""


@dataclass(frozen=True)
class StickerWarning:
    """A repeated sticker name in one scan."""

    scan: str
    name: str
    count: int


@dataclass(frozen=True)
class ProjectView:
    """Values read together for the open project."""

    root: Path | None = None
    settings: CloudetSettings = field(default_factory=CloudetSettings)
    scans: ScanSet = field(default_factory=ScanSet)
    registration: dict | None = None
    transforms: dict[str, np.ndarray] = field(default_factory=dict)
    adjustment_id: str | None = None
    previous_adjustment_id: str | None = None
    solution: str | None = None
    pending: PendingAdjustment | None = None
    input_revision: int = 0
    catalogue: ProjectCatalogue = field(default_factory=ProjectCatalogue)
    network_check: NetworkCheck = field(default_factory=NetworkCheck)
    read_problems: dict[str, ReadProblem] = field(default_factory=dict)
    measure_solution_notice: SolutionNotice | None = None
    pane_diagnostics: dict[str, DiagnosticNotice] = field(default_factory=dict)
    sticker_warning: StickerWarning | None = None


@dataclass(frozen=True)
class WorkInputs:
    """Identify a request by the project, input revisions, and what it computes."""

    project: int
    purpose: str
    selection: tuple
    versions: tuple


class ProjectState:
    """Publish one project's current view, selection and Mark editing session."""

    def __init__(self):
        self.view = ProjectView()
        self.mark_guides = MarkGuideCache()
        self.mark: ProjectModel | None = None
        self.selection = ProjectSelection()
        self._opening = 0
        self._requests: dict[str, WorkInputs] = {}
        self._listeners: list[Callable[[frozenset[str]], None]] = []
        self._unsubscribe_mark = None

    @property
    def project_generation(self) -> int:
        """Identify this opening of the project, including reopenings of the same path."""
        return self._opening

    def subscribe(self, listen: Callable[[frozenset[str]], None]) -> Callable[[], None]:
        """Listen for the names of the changed parts of the project."""
        self._listeners.append(listen)
        return lambda: self._listeners.remove(listen) if listen in self._listeners else None

    def close(self) -> None:
        """Disconnect project subscribers and retire outstanding requests."""
        self._listeners.clear()
        self._connect_mark(None)
        self._requests.clear()
        self.selection = ProjectSelection()

    def open(self, root: Path | None) -> None:
        """Replace the view and invalidate requests from the previous project."""
        self._opening += 1
        self.view = ProjectView(root=root)
        self.mark_guides = MarkGuideCache()
        self.selection = ProjectSelection()
        self._requests.clear()
        self._connect_mark(None)
        self._notify("project", "mark")

    def update(self, **values) -> None:
        """Publish related changes together before notifying listeners."""
        catalogue = values.pop("catalogue", self.view.catalogue)
        self.publish_catalogue(catalogue, changes=values)

    def publish_catalogue(self, catalogue, *, changes=None) -> None:
        """Notify catalogue differences and all supplied view fields, even when field values are unchanged."""
        parts = self.view.catalogue.changed_records(catalogue)
        self.view = replace(self.view, catalogue=catalogue, **(changes or {}))
        selection = self._retain_catalogue_keys(catalogue, parts)
        selection_changed = self.selection != selection
        self.selection = selection
        self._notify(*(f"catalogue_{name}" for name in parts), *(changes or {}),
                     *(("selection",) if selection_changed else ()))

    def _retain_catalogue_keys(self, catalogue, changes):
        if not self.selection.keys or not changes.intersection(("objects", "photo")):
            return self.selection
        objects, photo = catalogue.objects, catalogue.photo
        owners = {owner.id for owner in objects.objects} if objects is not None else set()
        faces = {face.id: face for _, face in objects.faces()} if objects is not None else {}

        def exists(key):
            if "objects" in changes:
                if isinstance(key, ObjectKey):
                    return key.identity is None or key.identity in owners
                if isinstance(key, FaceKey):
                    return key.identity in faces
                if isinstance(key, FaceInputKey):
                    face = faces.get(key.face)
                    return face is not None and (bool(face.photo) if key.source is None
                                                 else key.source.index_in(face.sources) is not None)
            if "photo" in changes and isinstance(key, PhotoPointKey) and key.name is not None:
                return photo is not None and photo.get(key.name) is not None
            return True

        return self.selection.retaining(exists)

    def revise_catalogue(self, **records):
        """Adopt records returned by a successful save or Undo."""
        self.publish_catalogue(replace(self.view.catalogue, **records))

    def show_diagnostic(self, pane, description, *, stale_reason=""):
        """Record the displayed diagnostic and any reason it is out of date."""
        notice = DiagnosticNotice(description, stale_reason)
        existing = self.view.pane_diagnostics
        if notice != existing.get(pane):
            self.update(pane_diagnostics={**existing, pane: notice})

    def publish_objects(self, objects) -> None:
        """Adopt the catalogue returned by a completed object edit or its undo."""
        self.revise_catalogue(objects=objects)

    def bind_mark(self, session: ProjectModel, *, saved=None) -> None:
        """Attach the editing session, which retains ownership of its group edits."""
        self._connect_mark(session, saved=saved)
        self._notify("mark")

    def _connect_mark(self, session: ProjectModel | None, *, saved=None):
        if self._unsubscribe_mark is not None:
            self._unsubscribe_mark()
        self.mark = session

        def mark_changed(change):
            selection_changed = session.open_sid in change.sids and self._adopt_mark_focus(session)
            if "saved" in change.kinds and saved is not None:
                saved(change.sids)
            self._notify("mark", *(("selection",) if selection_changed else ()))

        self._unsubscribe_mark = None if session is None else session.subscribe(mark_changed)

    def _adopt_mark_focus(self, session):
        scan, view = session.open_sid, session.view()
        plane_keys = tuple(PlaneKey(scan, identity) for identity in sorted(view.selected_planes))
        current = PlaneKey(scan, view.active_plane_id) if view.active_plane_id in view.selected_planes else None
        if view.focus == "circle" and view.active_plane_id is not None:
            current = CircleKey(scan, view.active_plane_id, view.circle_index)
            plane_keys += tuple(CircleKey(scan, view.active_plane_id, index) for index in sorted(view.selected_circles))
        kinds = PlaneKey, CircleKey
        if plane_keys == self.selection.of_type(kinds) and current == self.selection.first(kinds):
            return False
        updated = self.selection.replace(kinds, plane_keys, current=current)
        changed = updated != self.selection
        self.selection = updated
        return changed

    def select_mark_planes(self, planes, *, primary=None):
        """Apply a tree or viewport selection to the open scan's edit context."""
        session = self.mark
        planes = tuple(planes)
        document = session.doc() if session is not None else None
        if document is None or any(key.scan != session.open_sid or key.identity not in document.ids for key in planes):
            return
        session.select_planes((key.identity for key in planes), primary.identity if primary is not None else None)

    def select_mark_circle(self, key):
        """Focus a circle in the open scan while retaining the edit snapshot."""
        self.select_mark_circles((key,), primary=key)

    def select_mark_circles(self, keys, *, primary=None):
        """Apply the circle selection from the Browser, Markers table or map."""
        session = self.mark
        if session is None or session.open_sid is None:
            return
        if primary is None:
            view = session.view()
            if view.active_plane_id is not None and view.focus == "circle":
                session.select(view.active_plane_id)
            return
        if primary.scan == session.open_sid:
            indices = {key.index for key in keys if (key.scan, key.plane) == (primary.scan, primary.plane)}
            session.select(primary.plane, "circle", primary.index, sid=primary.scan, circle_indices=indices)

    def focus_selected_mark_plane(self):
        """Apply a placed plane choice if its scan is already open in Mark."""
        current = self.selection.current
        if isinstance(current, PlaneKey):
            planes = (key for key in self.selection.of_type(PlaneKey) if key.scan == current.scan)
            self.select_mark_planes(planes, primary=current)

    def open_mark_scan(self, scan):
        """Open a Mark scan with its shared plane choice in one notification."""
        with self.mark.transaction():
            self.mark.open_scan(scan)
            self.focus_selected_mark_plane()

    def select_overlap(self, pair) -> None:
        """Choose an overlap, preserving its face if the same pair is selected."""
        overlap = self.selection.first(OverlapKey)
        if overlap is not None and overlap.matches(pair):
            return
        self.update_selection((OverlapKey, ObservationKey, *POSITION_TYPES), (OverlapKey(pair),))

    def select_overlap_face(self, pair, index, placement) -> None:
        """Choose a face of the active overlap."""
        overlap = self.selection.first(OverlapKey)
        if overlap is not None and overlap.matches(pair):
            self.update_selection(OverlapKey, (replace(overlap, face=index, placement=placement),))

    def update_selection(self, key_types, keys, *, current=None):
        """Publish a changed selection once for all its views."""
        before = self.selection
        after = before.replace(key_types, keys, current=current)
        previous_overlap, overlap = before.first(OverlapKey), after.first(OverlapKey)
        if previous_overlap is not None and overlap is None and after.first(POSITION_TYPES) is None:
            after = after.replace(POSITION_TYPES, (PositionKey(None),), current=after.current)
        if after == before:
            return
        self.selection = after
        overlap_changed = previous_overlap != overlap
        self._notify("selection", *(("overlap",) if overlap_changed else ()))

    def select_photo_points(self, names, *, primary=None):
        """Share the photo points selected by a click or a drag."""
        keys = tuple(PhotoPointKey(name) for name in sorted(names))
        self.update_selection(PhotoPointKey, keys, current=PhotoPointKey(primary) if primary in names else None)

    def registration_versions(self) -> tuple:
        """Identify the settings and inputs used by the registration calculations."""
        settings = self.view.settings.registration
        fields = repr(sorted(asdict(settings).items()))
        versions = input_versions(self.view.root, index_only=True, photo_objects=bool(settings.photogrammetry_exclude))
        records = tuple(sorted((name, revision.get("sha256"), revision.get("error"))
                               for name, revision in versions.items() if name != "settings"))
        return fields, records

    def request(self, purpose: str, selection: tuple = (), versions: tuple = ()) -> WorkInputs:
        """Record a work request independent of a widget or a thread."""
        work = WorkInputs(self._opening, purpose, selection, versions)
        self._requests[purpose] = work
        return work

    def accepts(self, request: WorkInputs) -> bool:
        """Whether the request is still wanted for the open project."""
        return request == self._requests.get(request.purpose)

    def _notify(self, *parts: str) -> None:
        changed = frozenset(parts)
        for listener in tuple(self._listeners):
            if listener in self._listeners:
                listener(changed)
