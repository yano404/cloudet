"""Display objects and their measured faces and reference points."""


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.appearance import CAUTION_COLOUR
from cloudet.data.observation_ownership import observation_owner
from cloudet.gui.common.catalogue_selection import CATALOGUE_TYPES, catalogue_row_key, decode_catalogue_row
from cloudet.gui.common.item_selection import ItemSelectionBinding
from cloudet.gui.common.jobs import JobAccess, JobPurpose, RequestOptions
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.tree_updates import append_tree_row, clear_tree, rebuild_tree
from cloudet.gui.project_selection import FaceInputKey, FaceKey, PhotoPointKey
from cloudet.gui.register.objects_ops import proposal_flag, proposal_text
from cloudet.gui.register.object_scene import link_counts
from cloudet.gui.register.object_scene_actions import ObjectSceneActions
from cloudet.gui.register.sticker_pair_scene import LONG_LINK_COLOUR, pair_description
from cloudet.gui.register.observation_rows import photo_sigma
from cloudet.gui.register.reference_cone_view import ReferenceConeView, cone_location
from cloudet.register import reference_points
from cloudet.register.match_layout import LONG_PAIR_MM
from cloudet.register.object_tree import (
    NO_PHOTOGRAMMETRY, ObjectDisplayRecords, catalogue_label_changes, load_objects_browser, proposal_words,
)
from cloudet.data.registration_files import photogrammetry_placement

from .object_actions import ObjectActions

__all__ = ["ObjectsTab"]

ORANGE, GREY, PURPLE = QColor(CAUTION_COLOUR), QColor(140, 140, 140), QColor("#7c3aed")


def _display_inputs(view):
    return view.catalogue, view.scans, view.settings, view.transforms, view.registration


@dataclass(frozen=True, eq=False)
class _ObjectsRead:
    root: Path
    revision: int
    view: object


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
        t = QTreeWidget()
        t.setHeaderLabels(["object › face › sticker › observation", "flag"])
        t.setColumnWidth(0, 158)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.itemSelectionChanged.connect(self._selection_changed)
        lay.addWidget(t, 1)
        self.tree = t
        self.edit_buttons = ()
        actions = QGridLayout()
        self.create_btn = QPushButton("Create from names…")
        self.set_rules_btn = QPushButton("Name rules…")
        self.set_rules_btn.clicked.connect(lambda: self.window.rules_action.trigger())
        actions.addWidget(self.set_rules_btn, 0, 1)
        self.update_create_button()
        self.create_btn.clicked.connect(lambda: self.window.guard(self.actions.create))
        actions.addWidget(self.create_btn, 0, 0)
        buttons = (
            ("New object…", self.actions.new_object, "Add an object"),
            ("Match to stickers", self.actions.match, "Match again with the project rules and keep manual links and exclusions"),
        )
        for i, (text, fn, tip) in enumerate(buttons, 2):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, f=fn: self.window.guard(f))
            actions.addWidget(button, i // 2, i % 2, 1, 2 if i == len(buttons) + 1 else 1)
        self.edit_buttons = tuple(actions.itemAt(index).widget() for index in range(actions.count()))
        for button in self.edit_buttons:
            button.setSizePolicy(QSizePolicy.Ignored, button.sizePolicy().verticalPolicy())
        actions.setColumnStretch(0, 1)
        actions.setColumnStretch(1, 1)
        lay.addLayout(actions)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(self.summary.fontMetrics().height())
        self.summary.setObjectName("muted")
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
        self.items: dict = {}  # data tuple -> item (tests find rows)
        self.photo_rows = {}
        self.tree_selection = ItemSelectionBinding(window.project_state, t, key_types=CATALOGUE_TYPES,
                                                   index_for=lambda key: t.indexFromItem(self._selection_row(key)),
                                                   key_for=lambda index: decode_catalogue_row(index.data(Qt.UserRole)))
        self.scene_actions = ObjectSceneActions(self)
        t.setContextMenuPolicy(Qt.CustomContextMenu)
        t.customContextMenuRequested.connect(self.scene_actions.browser_context)
        window.catalogue_edits.subscribe("register", self._restore_catalogue)

    def update_create_button(self) -> None:
        for button in self.edit_buttons:
            button.setEnabled(not self.window.files.read_only)
        settings = self.window.project_state.view.settings
        enabled = settings is not None and settings.name_rules.configured
        self.create_btn.setEnabled(enabled and not self.window.files.read_only)
        self.create_btn.setToolTip("Preview additions from the project's naming rules." if enabled else
                                   "No name rules yet: Name rules… first.")

    def _selection_changed(self):
        def adopt():
            if self.tree_selection.take_from_view():
                self.scene_actions.disarm_pairing()
                self.present_catalogue_selection(focus=True)
        return self.window.guard(adopt)

    def _selection_row(self, key):
        if isinstance(key, PhotoPointKey) and key.name is not None:
            return self.photo_rows.get(key.name)
        if isinstance(key, FaceInputKey):
            key = FaceKey(key.face)
        return self.items.get(catalogue_row_key(key))

    def present_catalogue_selection(self, *, focus=False, scroll=False):
        """Present the shared catalogue choice in the tree, scene and card."""
        item = self.tree.itemFromIndex(self.tree_selection.present_rows(scroll=scroll))
        self.scene_actions.show_selected_photos(focus=focus)
        self.selected(item)

    # ---------------------------------------------------------------- reading

    def shown(self) -> None:
        self.refresh()

    def refresh(self, *, completed=None) -> None:
        """Refresh the browser from a single set of saved inputs."""
        view = self.window.project_state.view
        if view.root is None:
            return
        self.update_create_button()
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
        request = _ObjectsRead(view.root, view.input_revision, view)
        message = "Reading the objects …" if self._current_completion() is None else "Updating Objects…"
        self.window.status(message, owner=request, workspace="register")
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
            if self._loaded is None:
                clear_tree(self.tree)
                self.items.clear()
            self.summary.setText("")
            return
        inputs, previous = _display_inputs(request.view), self._shown_inputs
        only_objects = previous is not None and inputs[0].changed_records(previous[0]) == {"objects"} and all(
            current is shown for current, shown in zip(inputs[1:], previous[1:]))
        self._shown_inputs = inputs
        self._display(worker.result, only_objects=only_objects)
        if self.shows_objects():
            completion = self._current_completion()
            if completion is None or completion.revision != request.revision:
                self.window.status("Objects ready", after=request, workspace="register")
                return
            owner = completion if completion.include_precheck else None
            self.window.status(completion.message, owner=owner, after=request, workspace="register")
            if owner is None:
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
        if self.window.status(f"{completion.message} · {detail}", 10_000, workspace="register", after=completion):
            self._completion = None

    def shows_objects(self):
        """Whether this tab currently owns the Register viewport."""
        return self.window.workspace == "register" and self.window.register_panes.tabs.currentWidget() is self.page

    def _display(self, browser, *, only_objects=False):
        previous = self._loaded
        self._loaded = browser
        self.scene_actions.load(browser)
        self.objs, self.refs = browser.objects, browser.references
        if browser is previous or (only_objects and self._update_labels(previous, browser)):
            if self.shows_objects():
                self.present_catalogue_selection()
        else:
            self.fill(browser.tree, browser.summary, browser.reference_error)

    def _update_labels(self, previous, browser):
        if previous.mark_links != browser.mark_links or previous.summary != browser.summary:
            return False
        labels = catalogue_label_changes(previous.tree, browser.tree)
        if labels is None or any(node.data not in self.items for node in labels):
            return False
        for node in labels:
            item = self.items[node.data]
            item.setText(0, node.label)
            item.setToolTip(0, node.tip or node.label)
        return True

    def fill(self, top, summary, reference_error) -> None:
        t = self.tree
        self.items = {}
        self.photo_rows = {}
        self.levels = {}
        counts = link_counts(self._loaded.mark_links)

        def add(parent, node):
            info = node.info
            if node.proposal is not None:
                self.levels[node.proposal['face']] = node.proposal
                old = proposal_words(node.proposal)[0]
                info = proposal_flag(node.proposal) + info[len(old):] if info.startswith(old) else info
            few_points, pairing = False, None
            if node.data and node.data[0] == "face" and node.label != NO_PHOTOGRAMMETRY:
                face = self.objs.face(node.data[1])
                count = counts.get(face.id, 0)
                info = f"Mark planes in {count} {'scan' if count == 1 else 'scans'}" if count else "No Mark plane · click one in 3D"
                few_points = len(face.photo) < 3
                if self._loaded.pairing is not None and face.photo:
                    pairing = self._loaded.pairing.summary(face.photo)
                if few_points:
                    info = f"{len(face.photo)} photo points · {info}"
            display = info if pairing is None else pair_description(pairing)
            item = append_tree_row(t, [node.label, display], node.data, parent=parent)
            set_scan_dot(item, node.scan, self.window.placed_view.colour)
            item.setToolTip(0, node.tip or node.label)
            if pairing is None:
                item.setToolTip(1, node.tip or info)
            else:
                long_pairs = f" · {pairing.long_count} longer than {LONG_PAIR_MM:g} mm" if pairing.long_count else ""
                item.setToolTip(1, f"{display}{long_pairs}\n{info}")
            colour = {"near limit": ORANGE, "no sticker": GREY, "excluded": GREY, "proposed": PURPLE}.get(node.flag)
            if colour is not None:
                for c in (0, 1):
                    item.setForeground(c, QBrush(colour))
            if few_points:
                item.setForeground(0, QBrush(QColor("#a52626")))
            if pairing is None and (few_points or info.startswith("No Mark plane")):
                item.setForeground(1, QBrush(QColor("#a52626")))
            if pairing is not None and pairing.long_count:
                item.setForeground(1, QBrush(QColor(LONG_LINK_COLOUR)))
            if node.data is not None:
                self.items.setdefault(tuple(node.data), item)
                if node.data[0] == "photo":
                    self.photo_rows[node.data[1]] = item
            for ch in node.children:
                add(item, ch)
            return item

        with rebuild_tree(t):
            for n in top:
                item = add(None, n)
                if n.data == ("unassigned photo",):
                    item.setExpanded(True)
        reference_notes = reference_error or self.add_references()
        self.summary.setText(reference_notes)
        self.summary.setToolTip(summary.text())
        if self.shows_objects():
            self.present_catalogue_selection()

    # ---------------------------------------------------------------- REFERENCE POINTS (the cones)

    def add_references(self) -> str:
        """Add the reference points and their observations from the browser inputs."""
        if self.refs is None:
            return ""
        t = self.tree
        catalog = self.window.project_state.view.scans
        scan_ids = set(catalog.ids())
        with QSignalBlocker(t):
            head = QTreeWidgetItem(["REFERENCE POINTS", ""])
            head.setFlags(Qt.ItemIsEnabled)
            head.setForeground(0, QBrush(GREY))
            t.addTopLevelItem(head)
            pts = self.refs.references.points
            names = [p.name for p in pts]
            span = f"{names[0]}…{names[-1]}" if len(names) > 1 else (names[0] if names else "none")
            worlds = sum(1 for p in pts if p.world is not None)
            cones = QTreeWidgetItem([f"Cones {span}", f"{len(pts)} · world: {worlds or 'none'}"])
            cones.setData(0, Qt.UserRole, ("cones",))
            self.items[("cones",)] = cones
            for p in pts:
                owners = [observation_owner(catalog, obs, marker=p.name) for obs in p.observations]
                scans = " · ".join(cone_location(owner) for owner in owners)
                it = QTreeWidgetItem([p.name, scans if p.world is None else f"world: {p.world.use} · {scans}"])
                it.setData(0, Qt.UserRole, ("cone", p.name))
                self.items[("cone", p.name)] = it
                for o, owner in zip(p.observations, owners):
                    sig = reference_points.point_sigma_text(o.covariance)
                    ch = QTreeWidgetItem([f"{cone_location(owner)} · probe", ("" if o.use else "not used · ")
                                          + (f"σ {sig}" if sig else "σ: file default")])
                    ch.setData(0, Qt.UserRole, ("cone_obs", p.name, o.scan))
                    location = cone_location(owner)
                    set_scan_dot(ch, location if location in scan_ids else None, self.window.placed_view.colour)
                    if not o.use:
                        ch.setForeground(0, QBrush(GREY))
                    it.addChild(ch)
                    self.items[("cone_obs", p.name, o.scan)] = ch
                cones.addChild(it)
            t.addTopLevelItem(cones)
        return "\n".join(self.refs.notes)

    # ---------------------------------------------------------------- the card

    def selected(self, item) -> None:
        data = None if item is None else item.data(0, Qt.UserRole)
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
                ("Select in 3D", self.scene_actions.show_photo, "Click a point or hold Ctrl or Cmd while dragging")])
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
