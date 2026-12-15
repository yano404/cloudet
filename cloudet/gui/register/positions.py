"""Coordinate the Positions browser, its edits, and the selected overlap."""

from functools import partial

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QSizePolicy, QTreeView, QVBoxLayout, QWidget

from cloudet.gui.project_selection import OverlapKey, POSITION_TYPES
from cloudet.gui.common.notices import Notice
from cloudet.gui.common.commands import CommandButton, command
from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.jobs import JobName, JobOptions
from cloudet.gui.register.observation_rows import sticker_pairs
from cloudet.gui.register.overlap_rows import overlap_rows
from cloudet.data.overlap_exclusions import load_edge_exclusions
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.register.overlap_cache import edge_key
from cloudet.register import overlaps
from cloudet.register.overlaps import load_edges_for_browser, overlap_refresh_note
from cloudet.register.position_edits import cone_files
from cloudet.register.use_switch import set_use

from .overlap_card import OverlapCard
from .position_card import PositionCard
from .position_edits import PositionEdits
from .position_overview import ALL_POSITIONS, PositionOverview
from .position_tree import PositionTree, position_selection_key
from .review_operations import ReviewOperations


@dataclass(frozen=True)
class PositionMembership:
    """Group the recorded observations by device position."""

    files: dict
    pairs: dict
    stickers: dict

    @classmethod
    def from_observations(cls, scans, markers, matches):
        """Group the displayed observations and photogrammetry pairs by position."""
        stickers = {}
        for observation in markers or ():
            if observation.kind == "sticker" and observation.scan in scans:
                position = scans.get(observation.scan).position_key
                stickers.setdefault(position, {}).setdefault(observation.marker, []).append(observation)
        return cls(cone_files(markers, scans), sticker_pairs(matches), stickers)


class Positions:
    """Coordinate the Positions page and dispatch selection to its cards."""

    def __init__(self, window):
        self.window = window
        self.edits = PositionEdits(window, self)
        self.page = QWidget()
        layout = QVBoxLayout(self.page)
        layout.setContentsMargins(0, 4, 0, 0)
        tree = QTreeView()
        self.index = PositionTree(tree, window.placed_view.colour)
        tree.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.index.model.edited.connect(self._position_edited)
        tree.setColumnWidth(0, 190)
        tree.setToolTip("Each scan with its overlaps. flag: ✓ used; ⚠ the adjustment in use's leave-one-out test "
                        "below the project threshold; excluded: left out by a decision (why: on the card); not used: the ICP result or the "
                        "settings; * the adjustment in use differs from the next Adjust (press Adjust).")
        tree.selectionModel().currentChanged.connect(self._selection_changed)
        layout.addWidget(tree, 1)
        self.tree = tree
        self.compute_overlaps = command(window, "Compute overlaps", partial(window.guard, self.compute),
                                        tip="ICP between every overlapping pair of enabled scans (pairs computed before and "
                                            "unchanged are reused); the overlaps left out stay out")
        self.compute_btn = CommandButton(self.compute_overlaps)
        layout.addWidget(self.compute_btn)
        self.add_position = command(window, "New position…", partial(window.guard, self.edits.new_position))
        self.move_position = command(window, "Move to position…", partial(window.guard, self.edits.move_selected))
        self.move_position.setEnabled(False)
        self.move_button = CommandButton(self.move_position)
        self.position_buttons = (CommandButton(self.add_position), self.move_button)
        for button in self.position_buttons:
            button.setSizePolicy(QSizePolicy.Ignored, button.sizePolicy().verticalPolicy())
        layout.addLayout(ActionRow(self.position_buttons, equal=True))
        self.summary = Notice(role="muted")
        self.summary.setMinimumHeight(self.summary.fontMetrics().height())
        layout.addWidget(self.summary)
        self.rows = []
        self.by_pair = {}
        self.edges = None
        self.exclusions = []
        self.review = ReviewOperations(window, self)
        self.overview = PositionOverview(window)
        self.card = PositionCard(window, self.edits)
        self.position_card = self.card.widget

        self.overlap_card = OverlapCard(window, self)

    def _position_edited(self, key, column, value, _role):
        self.window.guard(partial(self._edit_position, key, column, value))

    def _selection_changed(self, index, _previous):
        if self.index.model.presenting:
            return
        data = index.siblingAtColumn(0).data(Qt.UserRole)
        selection = self.window.project_state.selection
        overlap = selection.first(OverlapKey)
        if overlap is not None and data and data[0] == "overlap" and overlap.matches(data[1:]):
            return
        position = position_selection_key(data)
        if overlap is None and position is not None and position == selection.first(POSITION_TYPES):
            return
        return self.window.guard(partial(self.selected, index))

    def shown(self) -> None:
        """Refresh visible records when the Positions tab is selected."""
        self.refresh()

    def refresh(self) -> None:
        """Read saved positions and overlaps and restore the selection."""
        self.sync_compute_button()
        self.add_position.setEnabled(not self.window.files.read_only)

        view = self.window.project_state.view
        root, scans = view.root, view.scans
        files = self.window.files
        self.edges = files.read_for_view("Overlaps", lambda: load_edges_for_browser(root, scans))
        self.exclusions = files.read_for_view("excluded_edges.json", lambda: load_edge_exclusions(root), default=[])
        self.rows = overlap_rows(self.edges, self.window.project_state.view.settings.registration, self.exclusions,
                                 self.window.project_state.view.registration, positions=scans.position_representatives())
        self.by_pair = {frozenset(row.pair): row for row in self.rows}
        self.membership = PositionMembership.from_observations(scans, view.catalogue.markers, view.catalogue.matches)
        self.window.position_visibility.load(root)
        self._describe()
        selection = self.window.project_state.selection.first((OverlapKey, *POSITION_TYPES))
        item = self.index.fill(scans, self.membership, self.rows, self.window.files.read_only,
                               self.window.position_visibility.includes, selection)
        self._show_position_choice(item)

    def _describe(self):
        view = self.window.project_state.view
        scans = view.scans
        params = view.settings.registration
        used_count = sum(row.used_next for row in self.rows)
        excluded_count = sum(row.excluded for row in self.rows)
        different_count = sum(row.differs for row in self.rows)
        counts = (f"{len(scans.positions)} positions · {len(scans)} scans · "
                  f"{sum(map(len, self.membership.files.values()))} cone values\n"
                  f"overlaps: {len(self.rows)} · used {used_count} · unticked {excluded_count} · "
                  f"by the rule {sum(row.by_rule for row in self.rows)}")
        self.summary.setToolTip(counts)
        missing = [p.name for p in scans.positions if not scans.members(p.id)]
        notices = [f"no scan: {', '.join(missing)}" if missing else "",
                   "No overlaps yet (Compute overlaps)." if not self.edges or not self.edges.records else "",
                   overlap_refresh_note(view.root, params) if params.use_edges else "Overlap use is off in the settings.",
                   f"{different_count} treated otherwise by the solution shown" if different_count else ""]
        self.summary.setText("\n".join(filter(None, notices)))

    def _edit_position(self, key, column, value):
        if not key or key[0] != "position":
            return
        position = key[1]
        if column == 1:
            visible = value in (Qt.Checked, Qt.Checked.value)
            if visible != self.window.position_visibility.includes(position):
                self.window.position_visibility.set_visible(position, visible)
                if self.tree.currentIndex().siblingAtColumn(0).data(Qt.UserRole) == ALL_POSITIONS:
                    self.overview.show(self.membership, fit=CameraFit.KEEP)
                self.index.update_visibility(position, visible)
            elif position:
                self.refresh()
        elif position and str(value).strip() != self.window.project_state.view.scans.position_name(position):
            self.edits.rename(position, str(value))

    @property
    def items(self):
        """Return the current tree index for each position-browser key."""
        return {key: self.index.model.index_for_branch(branch) for key, branch in self.index.items.items()}

    @property
    def nodes(self):
        """Return the current tree index for each branch."""
        return {branch: self.index.model.index_for_branch(branch) for branch in self.index.nodes}

    @property
    def look_result(self):
        """Return the displayed overlap's face extraction."""
        return self.overlap_card.look_result

    def reflect_overlap(self, selection):
        """Reveal the shared overlap and apply any selected face to its marks."""
        current = self.index.current_pair()
        if selection is None:
            if current is not None:
                fallback = self.window.project_state.selection.first(POSITION_TYPES)
                item = self.index.reveal_position_key(fallback)
                if self.window.register_panes.tabs.currentWidget() is self.page:
                    self._show_position_choice(item)
            return
        if current is None or not selection.matches(current):
            item = self.index.select_overlap(selection.pair)
            if item.isValid():
                self._show_position_choice(item)
        elif selection.face is not None:
            look = self.look_result
            if look is not None and selection.matches((look.source, look.target)):
                self.overlap_card.highlight(selection.face)

    def open_scan_review(self, scan):
        """Select the widest overlap of this scan and review its largest face difference."""
        row = max((row for row in self.rows if scan in row.pair and row.inliers), key=lambda item: item.inliers,
                  default=None)
        if row is None:
            self.index.select_scan(scan)
        else:
            self.overlap_card.review_largest(row.pair)
            self.window.register_panes.select_overlap(row.pair)

    def current_pair(self):
        """Return the selected overlap, if any."""
        selection = self.window.project_state.selection.first(OverlapKey)
        if selection is None:
            return None
        overlap = self.row(selection.pair)
        return overlap.pair if overlap is not None else None

    def row(self, pair):
        """Return the overlap diagnostics for a pair."""
        return self.by_pair.get(frozenset(pair))

    def selected(self, index) -> None:
        """Route the selected position or overlap to the appropriate card."""
        data = index.siblingAtColumn(0).data(Qt.UserRole)
        project = self.window.project_state
        if data and data[0] == "overlap":
            project.select_overlap(data[1:])
        else:
            key = position_selection_key(data)
            project.update_selection((*POSITION_TYPES, OverlapKey), (key,) if key is not None else ())
        self._show_position_choice(index)

    def _show_position_choice(self, index):
        data = index.siblingAtColumn(0).data(Qt.UserRole)
        kind = data[0] if data else None
        self.move_position.setEnabled(not self.window.files.read_only and kind in ("scan", "cone file"))
        if kind not in ("position", "cone file", "cone", "stickers", "sticker"):
            panes = self.window.register_panes
            if kind != "overlap":
                panes.register_right.setCurrentWidget(panes.summary.widget)
            panes.table.set_position(None)
        if data is None:
            return
        if data == ALL_POSITIONS:
            self.window.register_panes.set_card("")
            self.overview.show(self.membership, fit=CameraFit.SCENE)
            return
        if kind in ("stickers", "sticker"):
            self.card.show(self.membership, data[1], sticker=data[2] if kind == "sticker" else None)
            return
        if kind in ("position", "cone file", "cone"):
            self.card.show(self.membership, *data[1:])
            return
        if kind == "scan":
            identity = data[1]
            view = self.window.project_state.view
            scan = view.scans.get(identity)
            status = "registered" if identity in view.transforms else "not registered"
            self.window.register_panes.set_card(f"<b>SCAN {identity}</b> · {status}",
                                               tip=f"cloud: {scan.cloud if scan else ''}")
            self.window.placed_view.show_focus(SceneContent(scans=(identity,), label=identity))
            return
        overlap = self.row(data[1:])
        if overlap is not None:
            self.overlap_card.show_row(overlap)

    def exclude(self, pair, reason: str = "") -> None:
        """Untick an overlap's use (registration/excluded_edges.json; the reason optional)."""
        self.window.files.require_editable()

        try:
            said = set_use(self.window.project_state.view.root, ("overlap", *pair), False, reason)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def include(self, pair) -> None:
        """Let the next adjustment use an overlap that was left out."""
        self.window.files.require_editable()

        try:
            said = set_use(self.window.project_state.view.root, ("overlap", *pair), True)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def _changed(self, msg: str) -> None:
        self.window.files.refresh_from_disk()
        self.window.register_panes.table.fill()
        self.refresh()
        self.window.status(msg, workspace="register")

    def compute(self) -> None:
        """Compute overlaps in a project job and refresh their rows on completion."""
        self.window.files.require_editable()

        if self.worker is not None:
            raise UserError("overlaps are being computed")
        self.window.status_now("Computing the overlaps (ICP) and preparing Review reads …", workspace="register")
        self.window.files.refresh_from_disk(precheck=False)  # the settings as they are now
        root, params = Path(self.window.project_state.view.root), self.window.project_state.view.settings.registration

        self.compute_overlaps.setEnabled(False)
        state = self.window.project_state
        queue = self.window.job_queue
        inputs = state.request(JobName.COMPUTE_OVERLAPS)

        def done(edges):
            self.window.register_panes.present_result(
                JobName.COMPUTE_OVERLAPS, lambda _: self._computed(edges),
                current=lambda: queue.accepts(inputs) and state.view.settings.registration == params,
            )

        def compute(job):
            return overlaps.compute_edges(root, params, cancelled=job.cancelled,
                                          expected_conditions=edge_key(overlaps.overlap_conditions(params)))

        queue.submit(JobName.COMPUTE_OVERLAPS, compute,
                     done, options=JobOptions(
                inputs=inputs,
                on_finished=self.sync_compute_button,
                error_label="overlaps not computed",
            ))

    def sync_compute_button(self):
        """Allow a new overlap calculation after any completion."""
        if self.window.workspace == "register":
            self.compute_overlaps.setEnabled(not self.window.files.read_only and self.worker is None)

    @property
    def worker(self):
        """Return the active overlap calculation, if any."""
        return self.window.job_queue.active.get(JobName.COMPUTE_OVERLAPS)

    def _computed(self, edges) -> None:
        self.refresh()
        self.window.status_now(f"Overlaps computed: {len(edges.records)} pairs — Pre-check runs again", workspace="register")
        self.window.register_panes.precheck.run()

    def review_face(self, index, placement):
        """Review one face of the selected overlap."""
        self.review.open_face(self.look_result, index, placement)

    def change_review_placement(self, placement):
        """Change how the displayed face places its two scans."""
        view = self.window.register_panes.face_review
        self.review.open_face(view.look, view.face_index, placement)
