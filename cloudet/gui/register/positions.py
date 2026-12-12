"""Coordinate the Positions browser, its edits, and the selected overlap."""

from functools import partial

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QAbstractItemView, QGridLayout, QLabel, QPushButton, QSizePolicy, QTreeWidget, QVBoxLayout, QWidget

from cloudet.gui.common.jobs import JobName, JobOptions
from cloudet.gui.register.observation_rows import sticker_pairs
from cloudet.gui.register.overlap_rows import overlap_rows
from cloudet.data.markers import load_markers
from cloudet.data.photo_matches import load_matches
from cloudet.data.overlap_exclusions import load_edge_exclusions
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.register import overlaps
from cloudet.register.overlaps import load_edges_for_browser, overlap_settings_changed
from cloudet.register.position_edits import cone_files
from cloudet.register.use_switch import set_use

from .overlap_card import OverlapCard
from .position_card import PositionCard
from .position_edits import PositionEdits
from .position_overview import ALL_POSITIONS, PositionOverview
from .position_tree import PositionTree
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
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        t = QTreeWidget()
        t.setHeaderLabels(["position › scan · cones · stickers", "flag"])
        t.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        t.itemChanged.connect(self._position_edited)
        t.setColumnWidth(0, 190)
        t.setToolTip("Each scan with its overlaps. flag: ✓ used; ⚠ the adjustment in use's leave-one-out test "
                     "below the project threshold; excluded: left out by a decision (why: on the card); not used: the ICP result or the "
                     "settings; * the adjustment in use differs from the next Adjust (press Adjust).")
        t.currentItemChanged.connect(self._selection_changed)
        lay.addWidget(t, 1)
        self.tree = t
        self.compute_btn = QPushButton("Compute overlaps")
        self.compute_btn.setToolTip("ICP between every overlapping pair of enabled scans (pairs computed before and "
                                    "unchanged are reused); the overlaps left out stay out")
        self.compute_btn.clicked.connect(lambda: self.window.guard(self.compute))
        lay.addWidget(self.compute_btn)
        positions = QGridLayout()
        self.position_buttons = []
        for col, (text, action) in enumerate((("New position…", self.edits.new_position),
                                              ("Move to position…", self.edits.move_selected))):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, fn=action: self.window.guard(fn))
            button.setSizePolicy(QSizePolicy.Ignored, button.sizePolicy().verticalPolicy())
            positions.addWidget(button, 0, col)
            self.position_buttons.append(button)
            positions.setColumnStretch(col, 1)
            if action == self.edits.move_selected:
                self.move_button = button
                button.setEnabled(False)
        lay.addLayout(positions)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(self.summary.fontMetrics().height())
        self.summary.setObjectName("muted")
        lay.addWidget(self.summary)
        self.rows = []
        self.by_pair = {}
        self.edges = None
        self.exclusions = []
        self.review = ReviewOperations(window, self)
        self.overview = PositionOverview(window)
        self.index = PositionTree(t, window.placed_view.colour)
        self.card = PositionCard(window, self.edits)
        self.position_card = self.card.widget

        self.overlap_card = OverlapCard(window, self)
        self.show_look = self.overlap_card.show_look
        self.picked_in_3d = self.overlap_card.picked_in_3d

    def _position_edited(self, item, column):
        return self.window.guard(partial(self._edit_position, item, column))

    def _selection_changed(self, item, _previous):
        return self.window.guard(partial(self.selected, item))

    def shown(self) -> None:
        """Refresh visible records when the Positions tab is selected."""
        self.refresh()

    def refresh(self) -> None:
        """Read saved positions and overlaps and restore the selection."""
        self.sync_compute_button()
        for button in self.position_buttons:
            button.setEnabled(not self.window.files.read_only)

        root = self.window.project_state.view.root
        files = self.window.files
        scans = self.window.project_state.view.scans
        self.edges = files.read_for_view("Overlaps", lambda: load_edges_for_browser(root, scans))
        self.exclusions = files.read_for_view("excluded_edges.json", lambda: load_edge_exclusions(root), default=[])
        self.rows = overlap_rows(self.edges, self.window.project_state.view.settings.registration, self.exclusions,
                                 self.window.project_state.view.registration, positions=scans.position_representatives())
        self.by_pair = {frozenset(row.pair): row for row in self.rows}
        markers = files.read_for_view("markers.json", lambda: load_markers(root))
        matches = files.read_for_view("photogrammetry_matches.json", lambda: load_matches(root))
        self.membership = PositionMembership.from_observations(scans, markers, matches)
        self.window.position_visibility.load(root)
        self._describe()
        if not self.index.fill(self.window.project_state.view.scans, self.membership, self.rows, self.window.files.read_only,
                               self.window.position_visibility.includes, self.window.project_state.overlap):
            self.selected(None)

    def _describe(self):
        scans = self.window.project_state.view.scans
        n_used = sum(r.used_next for r in self.rows)
        n_ex = sum(r.excluded for r in self.rows)
        n_diff = sum(r.differs for r in self.rows)
        counts = (f"{len(scans.positions)} positions · {len(scans)} scans · "
                  f"{sum(map(len, self.membership.files.values()))} cone values\n"
                  f"overlaps: {len(self.rows)} · used {n_used} · unticked {n_ex} · by the rule {sum(r.by_rule for r in self.rows)}")
        self.summary.setToolTip(counts)
        missing = [p.name for p in scans.positions if not scans.members(p.id)]
        notices = [f"no scan: {', '.join(missing)}" if missing else "",
                   "No overlaps yet (Compute overlaps)." if not self.edges or not self.edges.records else "",
                   "ICP settings have changed. Run Compute overlaps."
                   if self.window.project_state.view.settings.registration.use_edges
                   and overlap_settings_changed(self.window.project_state.view.root, self.window.project_state.view.settings.registration) else "",
                   "Overlap use is off in the settings." if not self.window.project_state.view.settings.registration.use_edges else "",
                   f"{n_diff} treated otherwise by the solution shown" if n_diff else ""]
        self.summary.setText("\n".join(filter(None, notices)))

    def _edit_position(self, item, col):
        key = item.data(0, Qt.UserRole)
        if not key or key[0] != "position":
            return
        position = key[1]
        if col == 1:
            visible = item.checkState(1) == Qt.Checked
            if visible != self.window.position_visibility.includes(position):
                self.window.position_visibility.set_visible(position, visible)
                selected = self.tree.currentItem()
                if selected is not None and selected.data(0, Qt.UserRole) == ALL_POSITIONS:
                    self.overview.show(self.membership, fit=CameraFit.KEEP)
            elif position:
                self.refresh()
        elif position and item.text(0).strip() != self.window.project_state.view.scans.position_name(position):
            self.edits.rename(position, item.text(0))

    @property
    def items(self):
        return self.index.items

    @property
    def nodes(self):
        return self.index.nodes

    @property
    def d2(self):
        return self.overlap_card.d2

    @property
    def look_labels(self):
        return self.overlap_card.look_labels

    @property
    def look_result(self):
        return self.overlap_card.look_result

    def update_pose(self):
        """Refresh the position card when a Pre-check result arrives."""
        self.card.update_pose()

    def change_scans(self, position):
        """Edit the scans measured from a given position."""
        self.edits.change_scans(position)

    def select_overlap(self, pair):
        """Reveal an overlap from any of the Register panels."""
        self.window.register_panes.select_overlap(pair)

    def reflect_overlap(self, selection):
        """Reveal the shared overlap and apply any selected face to its marks."""
        current = self.index.current_pair()
        if selection is None:
            if current is not None:
                with QSignalBlocker(self.tree):
                    item = self.index.select_overview()
                if self.window.register_panes.tabs.currentWidget() is self.page:
                    self.selected(item)
            return
        if current is None or not selection.matches(current):
            with QSignalBlocker(self.tree):
                item = self.index.select_overlap(selection.pair)
            if item is not None:
                self.selected(item)
        elif selection.face is not None:
            look = self.look_result
            if look is not None and selection.matches((look.source, look.target)):
                self.overlap_card.highlight(selection.face)

    def select_scan(self, scan_id):
        """Show the scan's entry in Positions."""
        self.index.select_scan(scan_id)

    def open_scan_review(self, scan):
        """Select the widest overlap of this scan and review its largest face difference."""
        row = max((row for row in self.rows if scan in row.pair and row.inliers), key=lambda item: item.inliers,
                  default=None)
        if row is None:
            self.select_scan(scan)
        else:
            self.overlap_card.review_largest(row.pair)
            self.select_overlap(row.pair)

    def current_pair(self):
        """Return the selected overlap, if any."""
        selection = self.window.project_state.overlap
        if selection is None:
            return None
        overlap = self.row(selection.pair)
        return overlap.pair if overlap is not None else None

    def same_look(self, look):
        """Whether the displayed ICP analysis describes this overlap."""
        return self.overlap_card.same_look(look)

    def is_current(self, look):
        """Whether the requested overlap is still selected."""
        return self.overlap_card.is_current(look)

    def row(self, pair):
        """Return the overlap diagnostics for a pair."""
        return self.by_pair.get(frozenset(pair))

    def selected(self, item) -> None:
        """Route the selected tree item to the appropriate card."""
        d = None if item is None else item.data(0, Qt.UserRole)
        pair = (d[1], d[2]) if d and d[0] == "overlap" else None
        self.window.project_state.select("positions", tuple(d) if d and pair is None else None)
        self.window.project_state.select_overlap(pair)
        self.move_button.setEnabled(not self.window.files.read_only and bool(d and d[0] in ("scan", "cone file")))
        if not d or d[0] not in ("position", "cone file", "cone", "stickers", "sticker"):
            self.window.register_panes.register_right.setCurrentWidget(self.window.register_panes.summary.widget)
            self.window.register_panes.table.set_position(None)
        if not d:
            return
        if d == ALL_POSITIONS:
            self.window.register_panes.set_card("")
            self.overview.show(self.membership, fit=CameraFit.SCENE)
            return
        if d[0] in ("stickers", "sticker"):
            self.card.show(self.membership, d[1], sticker=d[2] if d[0] == "sticker" else None)
            return
        if d[0] in ("position", "cone file", "cone"):
            self.card.show(self.membership, *d[1:])
            return
        if d[0] == "scan":
            s = self.window.project_state.view.scans.get(d[1])
            self.window.register_panes.set_card(f"<b>SCAN {d[1]}</b> · {'registered' if d[1] in self.window.project_state.view.transforms else 'not registered'}",
                              [("Move to position…", self.edits.move_selected, "Change position")],
                              tip=f"cloud: {s.cloud if s else ''}")
            self.window.placed_view.show_focus(SceneContent(scans=(d[1],), label=d[1]))
            return
        r = self.row(pair)
        if r is None:
            return
        self.overlap_card.show_row(r)

    def exclude(self, pair, reason: str = "") -> None:
        """Untick an overlap's use (registration/excluded_edges.json; the reason optional)."""
        self.window.files.require_editable()

        try:
            said = set_use(self.window.project_state.view.root, ("overlap", *pair), False, reason)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def include(self, pair) -> None:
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

        self.compute_btn.setEnabled(False)
        state = self.window.project_state
        queue = self.window.job_queue
        inputs = state.request(JobName.COMPUTE_OVERLAPS)

        def done(edges):
            self.window.register_panes.present_result(
                JobName.COMPUTE_OVERLAPS, lambda _: self._computed(edges),
                current=lambda: queue.accepts(inputs) and state.view.settings.registration == params,
            )

        queue.submit(JobName.COMPUTE_OVERLAPS, lambda job: overlaps.compute_edges(root, params, cancelled=job.cancelled),
                     done, options=JobOptions(
                inputs=inputs,
                on_finished=self.sync_compute_button,
                error_label="overlaps not computed",
            ))

    def sync_compute_button(self):
        """Allow a new overlap calculation after any completion."""
        if self.window.workspace == "register":
            self.compute_btn.setEnabled(not self.window.files.read_only and self.worker is None)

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

    def refresh_review(self):
        """Recalculate the displayed Review using the applied settings."""
        self.review.refresh_displayed()
