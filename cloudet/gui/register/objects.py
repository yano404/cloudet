"""Display objects and their measured faces and reference points."""


from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import monotonic


from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QSizePolicy,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.notices import Notice
from cloudet.gui.common.catalogue_selection import CATALOGUE_TYPES
from cloudet.gui.common.commands import CommandButton, REGION_GESTURE, command
from cloudet.gui.common.item_selection import ItemSelectionBinding
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.gui.common.objects_model import CatalogueView, ObjectsProxy, REGISTER_ROW_ROLE
from cloudet.gui.project_selection import FaceInputKey, FaceKey, PhotoPointKey
from cloudet.gui.register.objects_ops import proposal_text
from cloudet.gui.register.objects_rows import PURPLE, registration_rows
from cloudet.gui.register.object_scene_actions import ObjectSceneActions
from cloudet.gui.register.observation_rows import photo_sigma
from cloudet.gui.register.reference_cone_view import ReferenceConeView
from cloudet.register.object_tree import (
    ObjectDisplayRecords, catalogue_label_changes, load_objects_browser,
)
from cloudet.data.registration_files import photogrammetry_placement

from .object_actions import ObjectActions

__all__ = ["ObjectsTab"]

def _display_inputs(view):
    return view.catalogue, view.scans, view.settings, view.transforms, view.registration


@dataclass(frozen=True, eq=False)
class _ObjectsRead:
    root: Path
    revision: int
    view: object
    feedback: Callable[[str], None]
    started: float = field(default_factory=monotonic)


@dataclass(frozen=True, eq=False)
class _ObjectCompletion:
    message: str
    revision: int
    include_precheck: bool


class ObjectsTab:
    """Present the registered objects, observations and their selected cards."""
    def __init__(self, window):
        self.window = window
        self.actions = ObjectActions(self)
        self.cones = ReferenceConeView(window)
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.tree = QTreeView()
        self.model = window.objects_model
        self.proxy = ObjectsProxy(self.model, self.tree, view=CatalogueView.REGISTER)
        self.tree.setModel(self.proxy)
        self.tree.setColumnWidth(0, 158)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(-1, Qt.AscendingOrder)
        lay.addWidget(self.tree, 1)
        lay.addLayout(self._object_commands())
        self.summary = Notice(role="muted")
        self.summary.setMinimumHeight(self.summary.fontMetrics().height())
        lay.addWidget(self.summary)
        self.objs = None
        self.refs = None
        self._loaded = None
        self._cached = None
        self._shown_inputs = None
        self.reads = window.job_queue.latest(
            JobPurpose.REQUEST, self._read_objects, self._apply_objects, options=RequestOptions(
                access=JobAccess.PROJECT_RECORDS,
                current=lambda _: window.workspace == "register",
                remember=self._remember_objects,
                report_as="objects",
            ),
        )
        self._completion = None
        self.levels = {}
        self.tree_selection = ItemSelectionBinding(window.project_state, self.tree, key_types=CATALOGUE_TYPES,
                                                   index_for=self.register_index)
        self.scene_actions = ObjectSceneActions(self)
        self.tree.selectionModel().selectionChanged.connect(self._selection_changed)
        self.model.rows_reconciled.connect(self.tree_selection.present_rows)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.scene_actions.browser_context)
        window.catalogue_edits.subscribe("register", self._restore_catalogue)

    def _object_commands(self):
        window = self.window
        self.create_from_names = command(window, "Create from names…", partial(window.guard, self.actions.create))
        self.add_object_command = command(window, "New object…", partial(window.guard, self.actions.new_object),
                                  tip="Add an object")
        self.match_stickers = command(window, "Match to stickers", partial(window.guard, self.actions.match),
                                      tip="Match again with the project rules and keep manual links and exclusions")
        self.create_btn = CommandButton(self.create_from_names)
        self.set_rules_btn = CommandButton(window.rules_action)
        self.edit_buttons = (self.set_rules_btn, self.create_btn, CommandButton(self.add_object_command),
                             CommandButton(self.match_stickers))
        layout = QGridLayout()
        for button, (row, column, span) in zip(self.edit_buttons, ((0, 1, 1), (0, 0, 1), (1, 0, 1), (1, 1, 2))):
            button.setSizePolicy(QSizePolicy.Ignored, button.sizePolicy().verticalPolicy())
            layout.addWidget(button, row, column, 1, span)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        self.refresh_commands()
        return layout

    def refresh_commands(self) -> None:
        """Update the object commands for the current records and rules."""
        editable = not self.window.files.read_only
        settings = self.window.project_state.view.settings
        configured = settings.name_rules.configured
        self.add_object_command.setEnabled(editable)
        self.match_stickers.setEnabled(editable)
        self.create_from_names.setEnabled(configured and editable)
        self.create_from_names.setToolTip("Create objects and faces for unassigned markers using Name rules." if configured else
                                          "No name rules yet: Name rules… first.")

    def _selection_changed(self):
        if self.model.reconciling:
            return

        def adopt():
            if self.tree_selection.take_from_view():
                self.scene_actions.disarm_pairing()
                self.present_catalogue_selection(focus=True)
        return self.window.guard(adopt)

    def register_index(self, key):
        """Find the visible registration row for a saved catalogue key."""
        if isinstance(key, FaceInputKey):
            key = FaceKey(key.face)
        return self.proxy.mapFromSource(self.model.registration_index(key))

    def present_catalogue_selection(self, *, focus=False, scroll=False):
        """Present the shared catalogue choice in the tree, scene and card."""
        index = self.tree_selection.present_rows(scroll=scroll)
        self.scene_actions.show_selected_photos(focus=focus)
        self.show_object_card(index.data(REGISTER_ROW_ROLE))

    # ---------------------------------------------------------------- reading

    def shown(self) -> None:
        self.refresh()

    def refresh(self, *, completed=None) -> None:
        """Refresh the browser from a single set of saved inputs."""
        view = self.window.project_state.view
        if view.root is None:
            return
        self.refresh_commands()
        if completed is not None:
            self._completion = _ObjectCompletion(completed, view.input_revision, include_precheck=False)
        inputs = _display_inputs(view)
        pending = self.reads.wanted
        if pending is not None and pending.revision == view.input_revision and all(
                current is wanted for current, wanted in zip(inputs, _display_inputs(pending.view))):
            return
        if pending is None and self._shown_inputs is not None and all(
                current is shown for current, shown in zip(inputs, self._shown_inputs)):
            if self.shows_objects():
                self.present_catalogue_selection()
            return
        message = "Reading the objects …" if self._current_completion() is None else "Updating Objects…"
        feedback = self.window.status_line.start_background(message, active=self.shows_objects)
        request = _ObjectsRead(view.root, view.input_revision, view, feedback)
        self.reads.request(request)

    def after_stickers_saved(self, message, *, include_precheck=False, records=(), adopted=None):
        """Refresh the saved observations and schedule their network check independently of the browser."""
        if adopted:
            self.window.project_state.revise_catalogue(**adopted)
        self.window.files.inputs_changed(precheck=False, records=records)
        if self.shows_objects():
            revision = self.window.project_state.view.input_revision
            self._completion = _ObjectCompletion(message, revision, include_precheck)
            self.refresh()
        else:
            self.window.status(message, workspace=self.window.workspace)
        self.window.register_panes.precheck.after_reload(announce=False)

    def _current_completion(self):
        completion = self._completion
        if completion is not None and completion.revision != self.window.project_state.view.input_revision:
            self._completion = None
        return self._completion

    def publish_object_edit(self, objects, *, completed=None) -> None:
        """Use the saved object records immediately while the tree updates."""
        state = self.window.project_state
        if completed is not None:
            self._completion = _ObjectCompletion(completed, state.view.input_revision, include_precheck=False)
        state.publish_objects(objects)

    def _restore_catalogue(self, restored, message):
        self.publish_object_edit(restored.objects, completed=message)

    def _read_objects(self, request):
        previous = self._cached
        view = request.view
        catalogue = view.catalogue
        records = ObjectDisplayRecords(catalogue.objects, catalogue.photo, catalogue.markers, catalogue.matches,
                                       view.settings, view.transforms, photogrammetry_placement(view.registration),
                                       catalogue.mark_planes, catalogue.references, catalogue.reference_error)
        return lambda _job: load_objects_browser(request.root, previous, records=records, catalog=view.scans)

    def _remember_objects(self, request, result):
        self._cached = result

    def _apply_objects(self, request, worker):
        if worker.error is not None:
            self.window.files.note_read_problem("Objects", worker.error, blocks_adjust=False)
            self.summary.setText("")
            request.feedback("The objects could not be read.")
            return
        inputs, previous = _display_inputs(request.view), self._shown_inputs
        only_objects = previous is not None and inputs[0].changed_records(previous[0]) == {"objects"} and all(
            current is shown for current, shown in zip(inputs[1:], previous[1:]))
        self._shown_inputs = inputs
        self._display(worker.result, only_objects=only_objects)
        if self.shows_objects():
            completion = self._current_completion()
            if completion is None or completion.revision != request.revision:
                request.feedback("Objects ready")
                return
            self.window.status(completion.message, workspace="register", started=request.started)
            if not completion.include_precheck:
                self._completion = None
            else:
                precheck = self.window.register_panes.precheck
                if not precheck.stale():
                    self.show_precheck_feedback(precheck.result)

    def show_precheck_feedback(self, result):
        """Add fresh network uncertainty to the completion of the matching edit."""
        completion = self._current_completion()
        if completion is None or not completion.include_precheck or not self.shows_objects():
            return
        largest = result.largest(1)
        detail = f"largest 1σ now {largest[0].t_std_um:.0f} µm" if largest and result.ok else result.summary()
        self._completion = None
        self.window.status(f"{completion.message} · {detail}", 10_000, workspace="register")

    def shows_objects(self):
        """Whether this tab currently owns the Register viewport."""
        return self.window.workspace == "register" and self.window.register_panes.tabs.currentWidget() is self.page

    def _display(self, browser, *, only_objects=False):
        previous = self._loaded
        self._loaded = browser
        self.scene_actions.load(browser)
        self.objs, self.refs = browser.objects, browser.references
        labels_only = (only_objects and previous.mark_links == browser.mark_links and previous.summary == browser.summary
                       and catalogue_label_changes(previous.tree, browser.tree) is not None)
        if browser is not previous and not labels_only:
            presentation = registration_rows(browser, self.window.project_state.view.scans, self.window.placed_view.colour)
            self.levels = presentation.levels
            self.model.show_registration(presentation.rows)
            self.tree.expand(self.register_index(PhotoPointKey(None)))
            self.summary.setText(presentation.reference_notes)
            self.summary.setToolTip(browser.summary.text())
        if self.shows_objects():
            self.present_catalogue_selection()

    def show_object_card(self, data):
        """Show the card and scene for the indicated observation or saved object."""
        if data and data[0] in ("cones", "cone", "cone_obs"):
            try:
                self.cones.show(data, self.refs)
            except KeyError:
                self.window.register_panes.set_card("the reference points are being read again …")
            return
        if not data or data[0] in ("face", "object", "unassigned photo"):
            self.scene_actions.show(data[1] if data and data[0] == "face" else None,
                                    unassigned=bool(data and data[0] == "unassigned photo"))
        if not data or self.objs is None:
            return
        try:
            self._card_of(data)
        except KeyError:  # a row of the tree before the last change (it is being read again)
            self.window.register_panes.set_card("the objects are being read again …")

    def _card_of(self, data) -> None:
        kind = data[0]
        o = self.objs
        if kind == "unassigned photo":
            self.window.register_panes.set_card("<b>PHOTOGRAMMETRY POINTS</b>", [
                ("Select in 3D", self.scene_actions.show_photo, f"Click a point or use {REGION_GESTURE}.")])
        elif kind == "object" and data[1] is not None:
            obj = o.object(data[1])
            self.window.register_panes.set_card(f"<b>OBJECT {obj.name}</b><br>faces: {len(obj.faces)} · photogrammetry points: "
                              f"{sum(len(f.photo) for f in obj.faces)}",
                              [("Rename…", lambda: self.actions.ask_rename("object", obj.id, obj.name), "A new name"),
                               ("New face here…", lambda: self.scene_actions.edits.new_empty_face(self._loaded, obj.id), "Create a face in this object")],
                              tip=f"id {obj.id}")
        elif kind == "face":
            f = o.face(data[1])
            owner = o.owner(f.id)
            pr = self.levels.get(f.id)
            text = f"<b>FACE {owner.name if owner else 'Unassigned'} › {f.name}</b><br>photogrammetry points: {len(f.photo)}"
            face_tip = f"made by {(f.made or {}).get('by', '?')}"
            buttons = [("Rename…", lambda: self.actions.ask_rename("face", f.id, f.name), "A new name")]
            if pr is not None:
                text += f"<br><span style='color:{PURPLE.name()}'>" + proposal_text(pr) + "</span>"
                face_tip += "\ndistance from the largest level's plane: " + ", ".join(
                    f"{k} {v:+.1f}" for k, v in pr["distance_mm"].items())
                if "follows_name_rules" in pr:
                    face_tip += "\nFollows the project's face rules: " + ("yes" if pr["follows_name_rules"] else "no")
                buttons += [("Split as proposed", lambda: self.actions.edit("apply split", f.id, pr),
                             "Two (or more) faces, as the points' positions propose"),
                            ("Keep one face", lambda: self.actions.edit("reject split", f.id, pr), "Turn the proposal down")]
            if (f.made or {}).get("by") == "split":
                of = f.made.get("of")
                buttons.append(("Undo split", lambda: self.actions.edit("undo split", of), f"One face {of} again"))
            self.window.register_panes.set_card(text, buttons, tip=face_tip)
        elif kind == "photo":
            name = data[1]
            f = o.face_of_photo(name)
            pair = self._pair(name)
            layout = self._loaded.pairing
            segment = layout.segments.get(name) if layout is not None else None
            distance = f", {segment.distance_mm:.2f} mm" if segment is not None else ""
            how = ("no marked sticker within the limit (information only)" if pair is None else
                   f"{pair.state} pair with {pair.marker}{distance}"
                   + (f"<br>note: {pair.note}" if pair.note else ""))
            self.window.register_panes.set_card(f"<b>{name}</b> · PHOTOGRAMMETRY POINT<br>on {f.name if f else '—'}<br>"
                              f"{self._photo_values(name)}{how}",
                              [("Edit in table…", lambda: self.window.register_panes.inputs.edit_table("photogrammetry", ("photo", name)),
                                "The photogrammetry table, at this row"),
                               ("Select in 3D", lambda: self.scene_actions.show_photo(name), "Select this point in the object scene")])
            names = self.scene_actions.photos
            self.window.register_panes.table.select_keys([("photo", point) for point in sorted(names or {name})])
        elif kind == "obs":
            self.window.register_panes.set_card(f"<b>{data[2]}</b> in {data[1]} (that scan's frame)")
        elif kind == "sticker":
            self.scene_actions.show(data[1])
            self.window.register_panes.set_card(f"<b>{data[2]}</b> · Sticker linked by a Mark plane")

    def _photo_values(self, name: str) -> str:
        """XYZ and σ per axis of a photogrammetry point (with where the σ comes from)."""
        photo = None if self._loaded is None else self._loaded.photo
        p = None if photo is None else photo.get(name)
        if p is None:
            return ""
        return (f"XYZ {p.xyz[0]:.3f}, {p.xyz[1]:.3f}, {p.xyz[2]:.3f} (photogrammetry frame)<br>σ "
                f"{photo_sigma(p, photo.sigma_mm, self.window.project_state.view.settings.registration)}<br>")

    def _pair(self, name):
        matches = None if self._loaded is None else self._loaded.matches
        return None if matches is None else next((pair for pair in matches.pairs if pair.photo == name), None)
