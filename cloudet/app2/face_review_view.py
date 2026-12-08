"""R3's Review of one face, below the 3D view: the old window's Review (:mod:`cloudet.app2.review_part`) with, above
it, which face of which overlap it is, which solution places the scans, and the placement switch: "Solution" (the
joint solution) / "ICP only" (the source placed by this overlap's ICP alone)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

__all__ = ["FaceReviewView"]


class FaceReviewView(QWidget):
    def __init__(self, win):
        super().__init__()
        from cloudet.app2.review_part import EmbeddedReview

        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        row = QHBoxLayout()
        self._heading = "Choose a face of an overlap in the Positions tab."
        self._heading_tip = ""
        self.head = QLabel(self._heading)
        self.head.setTextFormat(Qt.PlainText)
        self.head.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.head, 1)
        self.place = {}
        for key, text, tip in (("joint", "Solution", "Both scans placed by the solution (its name in the line)"),
                               ("alone", "ICP only", "The source placed onto the target by this overlap's ICP: one transform from all "
                                            "the points the ICP used (not fitted to this face alone)")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.win.guard(lambda: self.win.scans_tab.review_face(
                self.face_index, k, self.look)))  # the overlap shown here, not the one chosen since
            row.addWidget(b)
            self.place[key] = b
        lay.addLayout(row)
        self._heading_row = row
        self.review = EmbeddedReview(win)
        lay.addWidget(self.review.widget, 1)
        self.face_index = 0
        self.placement = "joint"
        self.look = None
        self.current = False  # what it shows is the current selection (else its dock says so, greyed)
        self.rows = []
        self._dock = None
        for button in self.place.values():
            button.setEnabled(False)

    def attach_dock(self, dock) -> None:
        """Use the old Review's arrangement for each dock position."""
        self._dock = dock
        dock.dockLocationChanged.connect(self.review.dismiss_settings)
        dock.topLevelChanged.connect(self.review.dismiss_settings)
        dock.dockLocationChanged.connect(self._place)
        dock.topLevelChanged.connect(lambda _floating: self._place(self.win.dockWidgetArea(dock)))
        self._place(self.win.dockWidgetArea(dock))

    def _place(self, area) -> None:
        if self._dock.isFloating():
            area = Qt.RightDockWidgetArea if self.height() > self.width() else Qt.BottomDockWidgetArea
        self.review._placed(area)

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        super().resizeEvent(event)
        self._update_heading()
        if self._dock is not None and self._dock.isFloating():
            self._place(self.win.dockWidgetArea(self._dock))

    def _update_heading(self):
        button_width = sum(button.sizeHint().width() for button in self.place.values())
        width = max(0, self.width() - button_width - len(self.place) * self._heading_row.spacing())
        face = self.review.face if hasattr(self, "review") else None
        warning = ""
        if face is not None and face.mad_um > self.win.settings.rules.review_suspect_mad_um:
            warning = f" · spread {face.mad_um:.0f} µm (suspect)"
        metrics = self.head.fontMetrics()
        space = max(0, width - metrics.horizontalAdvance(warning))
        self.head.setText(metrics.elidedText(self._heading, Qt.ElideRight, space) + warning)
        warning_tip = f"\nFace spread {face.mad_um:.0f} µm (suspect)" if warning else ""
        self.head.setToolTip(self._heading_tip + warning_tip)

    def refresh_spread_warning(self):
        if self.look is not None:
            self._update_heading()

    def what(self) -> str:
        """What the Review shows, for its dock's title: "face A of 8–11"."""
        from cloudet.register.overlap_faces import LABELS

        if self.look is None:
            return ""
        return (f"face {LABELS[self.face_index]} of {self.look.source.replace('scan_', '')}–"
                f"{self.look.target.replace('scan_', '')}")

    def show_review(self, look, face_index: int, placement: str, face, gaps, solution: str, to_world, *,
                    current: bool = True, raise_dock: bool = True) -> None:
        from cloudet.register.face_gap import legend_entries
        from cloudet.register.overlap_faces import LABELS, face_hint, named_faces

        self.face_index, self.placement, self.look = face_index, placement, look
        self.current = current
        for k, b in self.place.items():
            b.setEnabled(True)
            b.setChecked(k == placement)
        f = named_faces(look.found)[face_index]
        Tt = self.win.transforms.get(look.target)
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
        gaps = dict(gaps) if isinstance(gaps, dict) else {g.scan: g for g in gaps}
        self.review.show(face, gaps, scans=[look.target, look.source], transforms=self.win.transforms,
                         to_world=to_world, title=title)
        self._update_heading()
        self.rows, _unseen = legend_entries(face, list(gaps.values()))
        self.win.dockset.mark("review", self.what() + (" · Solution" if placement == "joint" else " · ICP only"),
                              current=current)
        if raise_dock:
            self.win.dockset.raise_("review")
