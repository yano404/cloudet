"""Present an overlap face and connect its local sections to the registered view."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from cloudet.register.review_presentation import overlap_presentation
from cloudet.register.overlap_faces import LABELS, face_hint, named_faces

from cloudet.gui.common.review_view import ReviewView

__all__ = ["FaceReviewView"]


class FaceReviewView(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.review = None
        self._dock = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        row = QHBoxLayout()
        self._heading = "Choose a face of an overlap in the Positions tab."
        self._heading_tip = ""
        self._calculation = None
        self.head = QLabel(self._heading)
        self.head.setTextFormat(Qt.PlainText)
        self.head.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.head, 1)
        self.place = {}
        for key, text, tip in (("joint", "Joint solution", "Both scans placed by the solution (its name in the line)"),
                               ("alone", "ICP only", "The source placed onto the target by this overlap's ICP: one transform from all "
                                            "the points the ICP used (not fitted to this face alone)")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self._choose_placement(k))
            row.addWidget(b)
            self.place[key] = b
        lay.addLayout(row)
        self._heading_row = row
        self.review = ReviewView(window.guard, window.placed_view.colour,
                                 lambda: window.preferences.view.base_point_size, self.draw_sections,
                                 own_canvas=window.lifetime.views.callback)
        lay.addWidget(self.review.widget, 1)
        self.face_index = 0
        self.placement = "joint"
        self.look = None
        self.current = False  # what it shows is the current selection (else its dock says so, greyed)
        self.rows = ()
        self._displayed_face = None
        for button in self.place.values():
            button.setEnabled(False)

    def attach_dock(self, dock) -> None:
        """Keep the plots arranged for the dock and close displaced popups."""
        self._dock = dock
        dock.dockLocationChanged.connect(self.review.dismiss_settings)
        dock.topLevelChanged.connect(self.review.dismiss_settings)
        dock.dockLocationChanged.connect(self._place)
        dock.topLevelChanged.connect(lambda _floating: self._place(self.window.dockWidgetArea(dock)))
        self._place(self.window.dockWidgetArea(dock))

    def _place(self, area) -> None:
        if self._dock.isFloating():
            area = Qt.RightDockWidgetArea if self.height() > self.width() else Qt.BottomDockWidgetArea
        self.review.arrange(area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea))

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        super().resizeEvent(event)
        self._update_heading()
        if self._dock is not None and self._dock.isFloating():
            self._place(self.window.dockWidgetArea(self._dock))

    def _update_heading(self):
        button_width = sum(button.sizeHint().width() for button in self.place.values())
        width = max(0, self.width() - button_width - len(self.place) * self._heading_row.spacing())
        face = self._displayed_face if self.review is not None and self.review.face is not None else None
        warning = ""
        if face is not None and face.mad_um > self.window.project_state.view.settings.rules.review_suspect_mad_um:
            warning = f" · spread {face.mad_um:.0f} µm (suspect)"
        metrics = self.head.fontMetrics()
        space = max(0, width - metrics.horizontalAdvance(warning))
        heading, tip = self._heading, self._heading_tip
        if self._calculation is not None:
            _, placement = self._calculation
            heading = f"Computing {self.place[placement].text()} …"
            tip = "\n".join(filter(None, (heading, tip)))
        self.head.setText(metrics.elidedText(heading, Qt.ElideRight, space) + warning)
        warning_tip = f"\nFace spread {face.mad_um:.0f} µm (suspect)" if warning else ""
        self.head.setToolTip(tip + warning_tip)

    def _choose_placement(self, placement):
        self._select_displayed_placement()
        self.window.guard(lambda: self.window.register_panes.scans_tab.change_review_placement(placement))

    def _select_displayed_placement(self):
        for placement, button in self.place.items():
            button.setChecked(self.look is not None and placement == self.placement)

    def begin_calculation(self, request, placement):
        """Show which placement is being computed without selecting its button."""
        self._calculation = request, placement
        self._update_heading()

    def end_calculation(self, request, *, visible=True):
        """Restore the displayed heading when the current request has ended."""
        if self._calculation is not None and self._calculation[0] is request:
            self._calculation = None
            if visible:
                self.abandon_calculation()

    def abandon_calculation(self):
        """Forget the calculation when the user leaves its selection."""
        self._calculation = None
        self._select_displayed_placement()
        self._update_heading()

    def refresh_point_sizes(self):
        """Apply the local point-size preference to the displayed surface."""
        if self.review.face is not None:
            self.review.zoom_view.refresh_point_sizes(render=self.window.workspace == "register" and self.isVisible())

    def refresh_spread_warning(self):
        """Update the heading if the spread threshold has changed."""
        if self.look is not None:
            self._update_heading()

    def what(self) -> str:
        """What the Review shows, for its dock's title: "face A of 8–11"."""
        if self.look is None:
            return ""
        return (f"face {LABELS[self.face_index]} of {self.look.source.replace('scan_', '')}–"
                f"{self.look.target.replace('scan_', '')}")

    def show_review(self, look, face_index, placement, face, gaps, solution, to_world, *, transforms):
        """Present the computed face with its placement and solution."""
        self.face_index, self.placement, self.look = face_index, placement, look
        for button in self.place.values():
            button.setEnabled(True)
        self._select_displayed_placement()
        f = named_faces(look.found)[face_index]
        Tt = transforms.get(look.target)
        what = "radial difference from the cylinder (u: along its circumference, v: along its axis)" \
            if f.kind == "cylinder" else "heights from the common plane"
        pair = f"{look.source.replace('scan_', '')}–{look.target.replace('scan_', '')}"
        placed = (f"Solution {solution}" if placement == "joint" else "ICP only = this overlap's ICP (all its points)")
        title = f"face {LABELS[face_index]} of {pair} · {placed} · d over the whole face"
        self._heading = title
        self._heading_tip = (f"{title}\nface {LABELS[face_index]}: {face_hint(f, Tt)}\n{what}\n"
                             + ("both scans placed by the solution" if placement == "joint" else
                                f"the source placed by this overlap's ICP (one transform from all the points the ICP "
                                f"used, not fitted to this face), the target as solution {solution}")
                             + "\nd: over the whole face (the faces' table: over the ICP's points)")
        if self.review.face is not None and self._displayed_face is face:
            self._update_heading()
            return
        gaps = dict(gaps) if isinstance(gaps, dict) else {g.scan: g for g in gaps}
        presentation = overlap_presentation(face, gaps, (look.target, look.source), transforms, to_world)
        self._displayed_face = face
        self.review.show(presentation)
        self.rows = presentation.legend.entries
        self._update_heading()

    def mark_current(self, current):
        """Update the dock title and show section lines only for the active overlap."""
        self.current = current
        placement = " · Solution" if self.placement == "joint" else " · ICP only"
        self.window.dockset.mark("review", self.what() + placement, current=current)
        self.draw_sections()

    def draw_sections(self):
        """Draw the local sections on the overlap selected in Positions."""
        if self.current and self.window.register_panes.scans_tab.overlap_card.same_look(self.look):
            self.window.placed_view.set_overlay_lines(self.review.section_lines())
