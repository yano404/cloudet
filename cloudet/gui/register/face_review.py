"""Present an overlap face and connect its local sections to the registered view."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from cloudet.register.review_presentation import overlap_presentation
from cloudet.register.overlap_faces import LABELS, face_description, named_faces

from cloudet.gui.common.review_view import ReviewView

__all__ = ["FaceReviewView"]


class FaceReviewView(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.review = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        row = QHBoxLayout()
        self._heading = "Choose a face of an overlap in the Positions tab."
        self._heading_tip = ""
        self._calculation = None
        self.head = QLabel(self._heading)
        self.head.setTextFormat(Qt.RichText)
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
                                 own_canvas=window.lifetime.views.callback, preferences=window.preferences)
        lay.addWidget(self.review.widget, 1)
        self.face_index = 0
        self.placement = "joint"
        self.look = None
        self.rows = ()
        self._displayed_face = None
        for button in self.place.values():
            button.setEnabled(False)

    def attach_dock(self, dock) -> None:
        """Keep the plots arranged for the dock and close displaced popups."""
        self.window.dockset.follow_orientation(dock, self, self._arrange_plots,
                                               dismiss=self.review.dismiss_settings)

    def _arrange_plots(self, horizontal):
        self.review.arrange(not horizontal)

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        super().resizeEvent(event)
        self._update_heading()

    def _update_heading(self):
        button_width = sum(button.sizeHint().width() for button in self.place.values())
        width = max(0, self.width() - button_width - len(self.place) * self._heading_row.spacing())
        face = self._displayed_face if self.review is not None and self.review.face is not None else None
        limit = self.window.project_state.view.settings.rules.review_suspect_mad_um
        warning, warning_text = "", ""
        if face is not None and face.mad_um > limit:
            spread_number, limit_number = f"{face.mad_um:.0f}", f"{limit:g}"
            if float(spread_number) <= float(limit_number):
                spread_number, limit_number = str(float(face.mad_um)), str(float(limit))
            spread = f"spread {spread_number} µm"
            suspect = f"suspect: over {limit_number.removesuffix('.0')} µm"
            warning_text = f" · {spread} · {suspect}"
            warning = f" · {spread} · <b>{suspect}</b>"
        metrics = self.head.fontMetrics()
        space = max(0, width - metrics.horizontalAdvance(warning_text))
        heading, tip = self._heading, self._heading_tip
        if self._calculation is not None:
            _, placement = self._calculation
            heading = f"Computing {self.place[placement].text()} …"
            tip = "\n".join(filter(None, (heading, tip)))
        self.head.setText(escape(metrics.elidedText(heading, Qt.ElideRight, space)) + warning)
        self.head.setToolTip(tip + ('\n' + warning_text.removeprefix(' · ') if warning_text else ''))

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
        pair = f"{look.source.replace('scan_', '')} ↔ {look.target.replace('scan_', '')}"
        placed = (f"Solution {solution}" if placement == "joint" else "ICP only = this overlap's ICP (all its points)")
        title = f"face {LABELS[face_index]} of {pair} · {placed}"
        self._heading = title
        self._heading_tip = (f"{title}\nface {LABELS[face_index]}: {face_description(f, Tt)}\n{what}\n"
                             + ("both scans placed by the solution" if placement == "joint" else
                                f"the source placed by this overlap's ICP (one transform from all the points the ICP "
                                f"used, not fitted to this face), the target as solution {solution}")
                             + "\nReview compares the whole face. The table compares the ICP's points.")
        if self.review.face is not None and self._displayed_face is face:
            self._update_heading()
            return
        gaps = dict(gaps) if isinstance(gaps, dict) else {g.scan: g for g in gaps}
        presentation = overlap_presentation(face, gaps, (look.target, look.source), transforms, to_world)
        self._displayed_face = face
        self.review.show(presentation)
        self.rows = presentation.legend.entries
        self._update_heading()

    @property
    def matches_selection(self):
        """Whether the presented diagnostic still matches the selected overlap."""
        notice = self.window.project_state.view.pane_diagnostics.get("review")
        return notice is not None and not notice.stale_reason

    def mark_current(self, current):
        """Update the dock title and show section lines only for the active overlap."""
        placement = " · Solution" if self.placement == "joint" else " · ICP only"
        reason = "" if current else "From the previous selection. Choose a face to update it."
        self.window.project_state.show_diagnostic("review", self.what() + placement, stale_reason=reason)
        self.draw_sections()

    def draw_sections(self):
        """Draw the local sections on the overlap selected in Positions."""
        if self.matches_selection and self.window.register_panes.scans_tab.overlap_card.same_look(self.look):
            self.window.placed_view.set_overlay_lines(self.review.section_lines())
