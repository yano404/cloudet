"""The new window's frame (layout design 2026-12-01): the top row (Mark / Register / Measure, the run in use, the
frame), on the left the tabs (Objects / Reference points / Scans / Runs) with the selected thing's card below, in
the middle the 3D view with a table below, on the right the summary, at the bottom the status line.

Stage 1 builds Register (R1–R3); Mark and Measure say to use the current window. Nothing of the current window
is changed: the parts are reused (the 3D view, the reference points' tab and table) and the computations called.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError

__all__ = ["NewWindow", "run"]

WORKSPACES = ("mark", "register", "measure")
CARD_STYLE = "QLabel#card { background: #fafafa; border: 1px solid #ddd; border-radius: 4px; padding: 6px; }"


class NewWindow(QMainWindow):
    def __init__(self, project_dir: str | Path):
        super().__init__()
        from cloudet.app2.view3d import View3D

        self.closed = False
        self.workspace = "register"
        self.raise_errors = False  # tests: an error raises instead of being shown
        self.errors: list[str] = []
        self.project_root: Path | None = None
        self.scans = None
        self.settings = None
        self.transforms: dict = {}
        self.registration_doc: dict | None = None
        self.setWindowTitle("cloudet (new window)")
        self.resize(1240, 700)
        self.setStyleSheet(CARD_STYLE)

        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 4, 6, 0)
        outer.addLayout(self._build_top())
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self.view3d = View3D(self)
        self.register_page = self._build_register()
        self.other_page = QLabel("")
        self.other_page.setAlignment(Qt.AlignCenter)
        self.other_page.setWordWrap(True)
        self.pages.addWidget(self.register_page)
        self.pages.addWidget(self.other_page)
        self.statusBar().showMessage("Ready")
        self.open_project(project_dir)

    # ---------------------------------------------------------------- frame

    def _build_top(self) -> QHBoxLayout:
        row = QHBoxLayout()
        title = QLabel("<b>Workspace</b>")
        row.addWidget(title)
        self.ws_group = QButtonGroup(self)
        self.ws_buttons = {}
        for ws in WORKSPACES:
            b = QPushButton(ws.capitalize())
            b.setCheckable(True)
            b.setFlat(True)
            b.clicked.connect(lambda _=False, w=ws: self.guard(lambda: self.set_workspace(w)))
            self.ws_group.addButton(b)
            self.ws_buttons[ws] = b
            row.addWidget(b)
        self.ws_buttons["register"].setChecked(True)
        self.where = QLabel("")
        self.where.setStyleSheet("color: #2563eb")
        row.addWidget(self.where)
        row.addStretch()
        self.run_label = QLabel("")
        self.run_label.setToolTip("The registration in use (registration/transforms.json); the runs' history: "
                                  "Runs tab (a later stage)")
        row.addWidget(self.run_label)
        self.frame_label = QLabel("")
        self.frame_label.setObjectName("muted")
        row.addWidget(self.frame_label)
        return row

    def _build_register(self) -> QWidget:
        from cloudet.app2.inputs import Inputs
        from cloudet.app2.objects_tab import ObjectsTab
        from cloudet.app2.panels import ObservationsTable, SummaryPanel
        from cloudet.app2.scans_tab import ScansTab

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.inputs = Inputs(self)
        self.objects_tab = ObjectsTab(self)
        self.scans_tab = ScansTab(self)
        runs = QLabel("Runs: the runs' history (parent and trials, which one Measure uses) comes in a later stage.")
        runs.setWordWrap(True)
        runs.setAlignment(Qt.AlignTop)
        self.tabs.addTab(self.objects_tab.page, "Objects")
        self.tabs.addTab(self.scans_tab.page, "Scans")
        self.tabs.addTab(runs, "Runs")
        self.tabs.currentChanged.connect(lambda _i: self.guard(self.on_tab))
        ll.addWidget(self.tabs, 1)
        self.card = QLabel("")
        self.card.setObjectName("card")
        self.card.setWordWrap(True)
        self.card.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.card_box = QWidget()
        cb = QVBoxLayout(self.card_box)
        cb.setContentsMargins(0, 0, 0, 0)
        cb.addWidget(self.card)
        self.card_buttons = QHBoxLayout()
        cb.addLayout(self.card_buttons)
        ll.addWidget(self.card_box)
        split.addWidget(left)

        middle = QSplitter(Qt.Vertical)
        self.centre = QStackedWidget()  # the 3D view, or a review's maps (R3)
        self.centre.addWidget(self.view3d)
        middle.addWidget(self.centre)
        self.table = ObservationsTable(self)
        middle.addWidget(self.table.widget)
        middle.setSizes([430, 220])
        split.addWidget(middle)
        self.summary = SummaryPanel(self)
        split.addWidget(self.summary.widget)
        split.setSizes([320, 620, 280])
        return split

    def set_card(self, text: str, buttons=()) -> None:
        """The card below the tabs: ``text`` (rich text allowed) and its buttons [(label, fn, tip)]."""
        self.card.setText(text)
        while self.card_buttons.count():
            w = self.card_buttons.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.card_button = {}
        for label, fn, tip in buttons:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.guard(f))
            self.card_buttons.addWidget(b)
            self.card_button[label] = b

    def set_workspace(self, ws: str) -> None:
        self.workspace = ws
        self.ws_buttons[ws].setChecked(True)
        if ws == "register":
            self.pages.setCurrentWidget(self.register_page)
            self.where.setText("Register · registration/")
        else:
            self.pages.setCurrentWidget(self.other_page)
            self.where.setText(ws.capitalize())
            self.other_page.setText(f"{ws.capitalize()} is not in the new window yet.\n\nUse the current window for "
                                    f"it:  cloudet {self.project_root}\n\n(both windows open the same project)")

    def on_tab(self) -> None:
        if self.project_root is None:  # the tabs being built
            return
        self.refresh_from_disk()
        page = self.tabs.currentWidget()
        self.show_centre(None)
        self.view3d.show_focus(None)
        for tab in (self.objects_tab, self.scans_tab):
            if tab.page is page:
                tab.shown()
                return
        self.set_card("RUNS\nA later stage.")

    def show_centre(self, widget) -> None:
        """The middle: a review's maps (``widget``), or the 3D view (None)."""
        if widget is None:
            self.centre.setCurrentWidget(self.view3d)
            return
        if self.centre.indexOf(widget) < 0:
            self.centre.addWidget(widget)
        self.centre.setCurrentWidget(widget)

    # ---------------------------------------------------------------- project

    def open_project(self, project_dir) -> None:
        self.project_root = Path(project_dir)
        self.setWindowTitle(f"cloudet (new window) - {self.project_root.name}")
        self.view3d.clear_project()
        self.set_workspace(self.workspace)
        self.on_tab()

    def refresh_from_disk(self) -> None:
        """scans.json, the settings and the registration in use read again: the current window may have changed
        them (both windows open one project). Called when a tab is shown and before each action that uses them;
        nothing of them is kept between actions otherwise."""
        from cloudet.project import load_settings
        from cloudet.registration.scans import ScanSet, load_scans

        self.scans = load_scans(self.project_root) or ScanSet()
        self.settings = load_settings(self.project_root, warn=self.status)
        self.reload_registration()

    def reload_registration(self) -> None:
        """The registration in use read again (after Adjust in either window, a change of the overlaps)."""
        from cloudet.registration.files import load_registration
        from cloudet.registration.inputs import reference_text

        try:
            self.registration_doc = load_registration(self.project_root)
        except (OSError, ValueError) as e:
            self.registration_doc = None
            self.status(f"the registration cannot be read: {e}")
        doc = self.registration_doc or {}
        import numpy as np

        self.transforms = {s: np.asarray(T, float) for s, T in (doc.get("transforms") or {}).items()}
        self.run_label.setText(f"Run: <b>{self.run_name()}</b>")
        self.frame_label.setText(f"  frame: {reference_text(doc) if doc else '—'}")
        self.summary.fill()
        self.table.fill()

    def run_name(self) -> str:
        from cloudet.objects.runs import load_runs

        try:
            runs = load_runs(self.project_root)
        except (OSError, ValueError):
            runs = []
        doc = self.registration_doc
        if doc is None:
            return "none (not adjusted)"
        mine = [r for r in runs if r.extra.get("adjustment_id") == doc.get("adjustment_id")]
        if mine:
            return mine[-1].id
        return f"adjustment of {str(doc.get('created', '?'))[:16]}"

    # ---------------------------------------------------------------- services the parts use

    def status(self, msg: str) -> None:
        self.statusBar().showMessage(msg)

    def guard(self, fn, *, busy: bool = False) -> bool:
        """Run a user action: a UserError is said (a box that does not block, and the status line); anything
        else too, with its type. ``raise_errors`` (tests) raises instead."""
        try:
            fn()
            return True
        except Exception as e:  # noqa: BLE001 - every action's failure is shown, none is lost
            if self.raise_errors:
                raise
            text = str(e) if isinstance(e, UserError) else f"{type(e).__name__}: {e}"
            self.errors.append(text)
            self.status(f"error: {text}")
            box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self)
            box.setAttribute(Qt.WA_DeleteOnClose)
            box.open()
            return False

    def inputs_changed(self) -> None:
        """An input saved (the cones, the photogrammetry, the objects, the matches): everything that shows it is
        read again."""
        self.refresh_from_disk()
        if self.tabs.currentWidget() is self.objects_tab.page:
            self.objects_tab.refresh()

    def ask_open_file(self, title: str, filters: str) -> str:
        """A file to read ("" when none is chosen); tests answer it."""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, title, str(self.project_root or ""), filters)
        return path

    def run_dialog(self, dlg) -> int:
        """Every dialog of the new window goes through here (tests answer it)."""
        return dlg.exec()

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        """As the current window closes: no result is wanted any more, every worker (a child of the window) is
        asked to stop, then waited for — a QThread destroyed while running aborts the process. Compute overlaps
        stops after the pair it is on (the pairs done are kept, as its Cancel does)."""
        from cloudet.ui.workers import Worker

        self.closed = True
        workers = self.findChildren(Worker)
        for w in workers:
            w.stop()
        for w in workers:
            w.wait()
        super().closeEvent(ev)


def run(project_dir: str) -> int:
    from cloudet.ui.qt_helpers import install_qt_message_filter

    app = QApplication.instance() or QApplication(sys.argv[:1])
    install_qt_message_filter()
    w = NewWindow(project_dir)
    w.show()
    return app.exec()
