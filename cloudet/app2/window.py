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
    QDialog,
    QInputDialog,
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
        self.precheck_result = None  # the last Pre-check (cloudet.registration.precheck.PreCheck)
        self.precheck_key = None  # what it was computed for (settings and inputs)
        self.precheck_before = None  # the Pre-check before it (for other settings or inputs)
        self.pending = None  # an adjustment made here, not saved: (RegistrationResult, its doc, input versions)
        self.selected_run: str | None = None  # the run chosen in the Runs tab (shown), None: the solution in use
        self.jobs: dict = {}  # "precheck" | "adjust" | "check" -> its running worker
        self.face_cache: dict = {}  # the overlaps' faces found by Pre-check (they depend on the ICP result only)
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
        from cloudet.app2.panels import ObservationsTable
        from cloudet.app2.summary import SummaryPanel
        from cloudet.app2.scans_tab import ScansTab

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.inputs = Inputs(self)
        self.objects_tab = ObjectsTab(self)
        self.scans_tab = ScansTab(self)
        from cloudet.app2.runs_tab import RunsTab

        self.runs_tab = RunsTab(self)
        self.tabs.addTab(self.objects_tab.page, "Objects")
        self.tabs.addTab(self.scans_tab.page, "Scans")
        self.tabs.addTab(self.runs_tab.page, "Runs")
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
        for text, fn in (("Pre-check", self.show_precheck), ("Adjust", self.adjust), ("Check", self.check),
                         ("Compare…", self.compare), ("Save as trial…", self.save_trial)):
            self.summary.buttons[text].clicked.connect(lambda _=False, f=fn: self.guard(f))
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
        for tab in (self.objects_tab, self.scans_tab, self.runs_tab):
            if tab.page is page:
                tab.shown()
                return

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

    def refresh_from_disk(self, *, precheck: bool = True) -> None:
        """scans.json, the settings and the registration in use read again: the current window may have changed
        them (both windows open one project). Called when a tab is shown and before each action that uses them;
        nothing of them is kept between actions otherwise."""
        from cloudet.project import load_settings
        from cloudet.registration.scans import ScanSet, load_scans

        self.scans = load_scans(self.project_root) or ScanSet()
        self.settings = load_settings(self.project_root, warn=self.status)
        self.reload_registration()
        if precheck and self.precheck_stale():
            self.run_precheck()  # a setting or an input changed (in either window): run again (after the running one)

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

    # ---------------------------------------------------------------- the solution shown

    def shown_doc(self) -> tuple[dict | None, str]:
        """The solution the summary and the table show, and what to call it: an adjustment made here and not
        saved, else the run chosen in the Runs tab, else the registration in use."""
        from cloudet.objects.run_store import run_doc, run_label, run_names

        if self.pending is not None:
            return self.pending[1], "adjusted, not saved"
        if self.selected_run is not None:
            run = self.runs_tab.run(self.selected_run)
            try:
                return run_doc(self.project_root, run), f"run {run_label(run.id, run_names(self.project_root))}"
            except (AttributeError, OSError, ValueError) as e:
                self.status(f"run {self.selected_run} cannot be shown ({e}): the solution in use is shown")
                self.selected_run = None
        return self.registration_doc, f"run {self.run_name()}"

    def select_run(self, rid: str | None) -> None:
        """A run chosen in the Runs tab: the summary and the table show it."""
        if self.pending is not None and rid is not None:
            self.status("an adjustment not saved is shown: Save as trial… first, or Adjust again")
        self.selected_run = rid
        self.summary.fill()
        self.table.fill()

    def save_trial(self) -> None:
        """The adjustment made here saved as a run (a trial): its solution kept apart, its record with its parent
        (the run shown before Adjust, else the one Measure uses) and its inputs' versions. Measure is unchanged."""
        from cloudet.objects.run_store import check_run_name, rename_run, save_trial

        if self.pending is None:
            raise UserError("Adjust first: there is no adjustment to save")
        res, _doc, versions, parent = self.pending
        dlg = QInputDialog(self)
        dlg.setWindowTitle("Save as trial")
        dlg.setLabelText("Name of the trial (empty: its id); parent: " + (parent or "none") + ":")
        if self.run_dialog(dlg) != QDialog.Accepted:
            return
        name = dlg.textValue().strip()
        try:
            if name:
                check_run_name(self.project_root, name)  # before anything is written
            run = save_trial(self.project_root, res, versions, parent=parent)
        except (OSError, ValueError) as e:
            raise UserError(f"not saved: {e}") from e
        self.pending = None  # saved: whatever follows, it is not saved again
        self.selected_run = run.id
        self.runs_tab.refresh()
        self.summary.fill()
        self.table.fill()
        if name:
            try:
                rename_run(self.project_root, run.id, name)
            except (OSError, ValueError) as e:
                self.runs_tab.refresh()
                raise UserError(f"saved as trial {run.id}, without a name: {e} (Rename… in the Runs tab)") from e
        self.status(f"saved as trial {run.id} (parent {run.parent or 'none'}); Measure unchanged — Use in Measure… "
                    "in the Runs tab")
        self.runs_tab.refresh()
        self.summary.fill()
        self.table.fill()

    def busy(self) -> bool:
        return any(k in self.jobs for k in ("adjust", "check", "compare"))

    # ---------------------------------------------------------------- settings, Pre-check (R4, R5)

    def set_registration_settings(self, changes: dict) -> None:
        """The settings row changed: only the fields it changed (``changes``) are put on settings.json as it is
        now (read again just before: the current window may have changed others, which are kept), then the
        Pre-check runs again."""
        from dataclasses import replace

        from cloudet.project.store import load_settings, save_settings

        settings = load_settings(self.project_root, warn=self.status)
        params = replace(settings.registration, **changes)
        if params == settings.registration:
            return
        save_settings(self.project_root, replace(settings, registration=params))
        self.refresh_from_disk()
        self.status("settings of the next Adjust saved (settings.json): "
                    + ", ".join(f"{k} {v}" for k, v in changes.items()) + "; Pre-check runs again")
        self.run_precheck()

    def _precheck_key(self):
        from dataclasses import asdict

        from cloudet.objects.runs import input_versions

        v = input_versions(self.project_root)
        return (repr(sorted(asdict(self.settings.registration).items())),
                repr(sorted((k, d.get("sha256")) for k, d in v.items() if k != "settings")))

    def precheck_stale(self) -> bool:
        return self.precheck_result is None or self.precheck_key != self._precheck_key()

    def run_precheck(self) -> None:
        """Pre-check off the UI thread (about the time of an Adjust): one at a time; asked again while it runs, it
        runs again after with what is then on the disk."""
        from cloudet.registration.precheck import precheck

        if self.project_root is None:
            return
        if "precheck" in self.jobs:
            self._precheck_again = True
            return
        self._precheck_again = False
        self.refresh_from_disk(precheck=False)
        root, params, key = self.project_root, self.settings.registration, self._precheck_key()
        self.summary.precheck_line.setText("Pre-check: running …")
        cache = self.face_cache
        self._start("precheck", lambda c: precheck(root, params, face_cache=cache, cancelled=c),
                    lambda r: self._prechecked(r, key))

    def _prechecked(self, result, key) -> None:
        if self.precheck_result is not None and key != self.precheck_key:
            self.precheck_before = self.precheck_result  # what the change column compares with
        self.precheck_result, self.precheck_key = result, key
        self.status(result.summary())
        if getattr(self, "_precheck_again", False):
            self.run_precheck()
        if self.centre.currentWidget() is getattr(self, "precheck_view", None):
            self.precheck_view.show_result(result, self.settings.registration)
        self.summary.fill()

    def show_precheck(self) -> None:
        """Pre-check pressed: its table in the middle (R4), computed again."""
        from cloudet.app2.precheck_view import PrecheckView

        if getattr(self, "precheck_view", None) is None:
            self.precheck_view = PrecheckView(self)
        self.show_centre(self.precheck_view)
        if self.precheck_result is not None:
            self.precheck_view.show_result(self.precheck_result, self.settings.registration)
        self.run_precheck()

    # ---------------------------------------------------------------- Adjust, Check

    def adjust(self) -> None:
        """The joint adjustment with the settings row's settings: the current computation as it is
        (:func:`adjust_project`, nothing saved here); the window stays usable while it runs."""
        from cloudet.objects.runs import input_versions
        from cloudet.registration.results import adjust_project

        self.refresh_from_disk()
        if self.precheck_stale() or not self.precheck_result.ok:
            raise UserError("Pre-check first: " + ("the settings or the inputs changed since" if self.precheck_stale()
                                                   else self.precheck_result.reason))
        from cloudet.objects.run_store import measure_run

        root, params = self.project_root, self.settings.registration
        versions = input_versions(root)  # taken when the inputs are read: a change meanwhile is seen later
        parent = self.selected_run or measure_run(root)  # kept with this result (another Adjust failing keeps it)

        def done(res):
            from datetime import datetime, timezone

            from cloudet.registration.results import registration_doc

            doc = registration_doc(res)
            self.pending = (res, doc, versions, parent)
            self.status(f"adjusted (not saved) · {len(res.adjustment.scans)} scans · "
                        f"{doc['used_observations']}".replace("'", ""))
            self.pending_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.summary.fill()
            self.table.fill()

        self._start("adjust", lambda _c: adjust_project(root, params, save=False), done)

    def check_target(self):
        """What Check checks: the run shown (its id), or the registration in use (""); None for an adjustment not
        saved or none."""
        if self.pending is not None:
            return None
        if self.selected_run is not None:
            return self.selected_run
        return "" if self.registration_doc is not None else None

    def check(self) -> None:
        """The exact leave-one-out diagnosis (each observation left out, adjusted again, VCE again) of the solution
        shown; the solution is unchanged; saved with its id (leave_one_out.json). Cancelled by closing."""
        from cloudet.registration.loo import leave_one_out

        name = self.check_target()
        if name is None:
            raise UserError("Check checks a saved solution: save the adjustment first (Save as trial…)")
        self.refresh_from_disk()
        root, params = self.project_root, self.settings.registration

        def done(res):
            if res is None:
                self.status("check cancelled: nothing saved")
                return
            n = sum(1 for k in ("photogrammetry", "observations", "edges") for t in res[k].values() if t["p"] < 0.01)
            from cloudet.registration.loo import leave_one_out_path

            self.status(f"checked (each observation left out, adjusted again, VCE again): {n} with p < 0.01 · saved "
                        f"in {leave_one_out_path(root, name).name} with the solution's id; the solution unchanged")
            self.reload_registration()

        self._start("check", lambda cancelled: leave_one_out(root, params, cancelled=cancelled, name=name,
                                                             progress=lambda m, f: None), done)

    def compare_pair(self):
        """(parent, trial) Compare compares: the run shown and its parent ("" the solution in use without a
        record, when the run has no parent); None when there is nothing to compare."""
        from cloudet.objects.run_store import measure_run

        if self.pending is not None or self.selected_run is None:
            return None
        run = self.runs_tab.run(self.selected_run)
        if run is None:
            return None
        if run.parent is not None:
            return run.parent, run.id
        if self.registration_doc is not None and measure_run(self.project_root, self.runs_tab.runs) is None:
            return "", run.id
        return None

    def can_compare(self) -> bool:
        return self.compare_pair() is not None

    def compare(self) -> None:
        """Compare… (R8): the run shown against its parent, in the middle (a re-adjustment of the trial: off the UI
        thread)."""
        from cloudet.app2.runs_tab import CompareView
        from cloudet.objects.run_store import compare_runs, run_label, run_names

        pair = self.compare_pair()
        if pair is None:
            raise UserError("choose a trial with a parent in the Runs tab")
        self.refresh_from_disk()
        root, params = self.project_root, self.settings.registration
        names = run_names(root)
        labels = (run_label(pair[0], names) if pair[0] else "in use", run_label(pair[1], names))

        def done(res):
            if getattr(self, "compare_view", None) is None:
                self.compare_view = CompareView(self)
            self.compare_view.show_result(res, *labels)
            self.show_centre(self.compare_view)
            self.status(f"comparing {labels[1]} with its parent {labels[0]}")

        self._start("compare", lambda cancelled: compare_runs(root, params, pair[0], pair[1], cancelled=cancelled),
                    done)

    def _start(self, name: str, fn, done) -> None:
        """``fn(cancelled)`` off the UI thread; ``done(result)`` on it (an error is said). Closing the window asks
        it to stop and waits (closeEvent)."""
        from cloudet.app2.jobs import Job

        job = Job(fn, self)
        self.jobs[name] = job

        if name in self.jobs and self.jobs[name].isRunning():
            raise UserError(f"{name} is running already")

        def finished():
            if self.jobs.get(name) is job:
                del self.jobs[name]
            if self.closed:
                return
            if job.error is not None:
                self.summary.sync_buttons()
                if name == "precheck":
                    self.summary.precheck_line.setText(f"Pre-check failed: {job.error}")
                raise UserError(f"{name}: {job.error}") from job.error
            done(job.result)

        job.finished.connect(lambda: self.guard(finished))
        job.finished.connect(job.deleteLater)
        job.start()
        self.summary.sync_buttons()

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
            from cloudet.objects.run_store import run_label, run_names

            return run_label(mine[-1].id, run_names(self.project_root))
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
        elif self.tabs.currentWidget() is self.scans_tab.page:
            self.scans_tab.refresh()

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
        workers = self.findChildren(Worker)  # the jobs (Pre-check, Adjust, Check) among them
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
