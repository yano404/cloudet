"""Show and coordinate the workspaces of a single project."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

from cloudet.data.presence import ProjectPresence
from cloudet.data.project_state import ProjectState
from cloudet.gui.common.frame import (
    CARD_STYLE, DOCK_SEPARATOR_STYLE, ViewMenu, WindowToolbar, WorkspaceLayout, WorkspaceNavigation,
    WorkspaceKeys, WorkspacePages,
)
from cloudet.gui.common.messages import WindowActions, show_status
from cloudet.gui.common.viewport import View3D
from cloudet.gui.common.job_queue import JobQueue
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.project_windows import ProjectWindows, add_project_actions
from cloudet.gui.register.commands import RegistrationCommands
from cloudet.gui.register.name_rules import NameRules
from cloudet.gui.register.panes import RegisterPanes

__all__ = ["NewWindow", "run"]

class NewWindow(ProjectFiles, RegistrationCommands, NameRules, RegisterPanes, QMainWindow):
    def __init__(self, project_dir: str | Path, *, projects=None, register_layout=None):
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            # Offscreen Qt cannot reparent native siblings when a dock floats.
            QCoreApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
        super().__init__()
        self.closed = False
        self.projects = projects if projects is not None else ProjectWindows(type(self), current=self)
        self.workspace = "register"
        self.mark_host = None
        self.name_rules_dialog = None
        self.actions = WindowActions(self, self.status, self.mark_edit_active)
        self.project_state = ProjectState()
        self.project_state.subscribe(self._project_changed)
        self._project_presence = ProjectPresence()
        self.initialize_registration()
        self.job_queue = JobQueue(
            self, self.project_state, deliver=self.guard, blocked=self.mark_edit_active,
            closed=lambda: self.closed, changed=lambda: self.summary.sync_buttons(),
        )
        self.setWindowTitle("cloudet (new window)")
        self.resize(1240, 700)
        self.setStyleSheet(CARD_STYLE + DOCK_SEPARATOR_STYLE)

        from cloudet.gui.common.docks import DockSet

        toolbar = WindowToolbar(self, self._select_workspace)
        self.ws_group, self.ws_buttons = toolbar.group, toolbar.buttons
        self.mark_path, self.run_label, self.frame_label = toolbar.mark_path, toolbar.solution, toolbar.frame
        self.view3d = View3D(self)
        self.keys = WorkspaceKeys(self)
        self.pages = WorkspacePages()
        self.other_page = QLabel("")
        self.other_page.setAlignment(Qt.AlignCenter)
        self.other_page.setWordWrap(True)
        self.pages.addWidget(self.view3d)
        self.pages.addWidget(self.other_page)
        self.setCentralWidget(self.pages)
        self.dockset = DockSet(self)
        self._build_register()
        self.layout_states = WorkspaceLayout(self, self.dockset, self.WORKSPACE_LAYOUTS)
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
            {"mark": self._enter_mark, "register": self._enter_register, "measure": self._enter_measure},
        )
        self._build_view_menu()
        self.statusBar().showMessage("Ready")
        self._layout_ready = False
        try:
            self.open_project(project_dir)
            self.layout_states.initialize(self.workspace, captured=register_layout)
            self._layout_ready = True
            self.set_workspace(self.workspace)
        except Exception:
            self.finish_project_close(keep_layout=False)
            raise

    @property
    def jobs(self):
        return self.job_queue.active

    def start_job(self, name, calculate, done, **options):
        """Run a background calculation and deliver its current result."""
        self.job_queue.submit(name, calculate, done, **options)

    def mark_edit_active(self) -> bool:
        host = self.mark_host
        return host is not None and host.background_operation_pending()

    def _select_workspace(self, workspace):
        self.guard(lambda: self.set_workspace(workspace))

    WORKSPACE_LAYOUTS = {
        "register": {
            "areas": {"left": ["browser"], "right": ["registration"],
                      "bottom": ["observations", "review", "precheck", "compare"]},
            "sizes": {"browser": (300, None), "registration": (300, None), "observations": (None, 300)},
        },
        "mark": {
            "areas": {"left": ["mark_browser"], "right": ["mark_face"], "bottom": ["mark_markers"]},
            "sizes": {"mark_browser": (380, None), "mark_face": (390, None), "mark_markers": (None, 0.30)},
        },
    }

    MENU_TITLES = {"browser": "Browser", "observations": "Observations", "review": "Review",
                   "precheck": "Pre-check", "compare": "Compare", "registration": "Registration"}

    def _build_view_menu(self) -> None:
        self.project_menu = self.menuBar().addMenu("Project")
        self.project_actions = add_project_actions(self.project_menu, self.projects.choose)
        self.project_menu.addSeparator()
        self.rules_action = self.project_menu.addAction("Name rules…")
        self.rules_action.triggered.connect(lambda: self.guard(self.edit_name_rules))
        self.mark_project_actions = ()
        self.view_controls = ViewMenu(self, self.dockset, self.MENU_TITLES, lambda: self.guard(self.reset_layout))
        self.view_menu, self.menu_actions = self.view_controls.menu, self.view_controls.actions
        self.reset_layout_action = self.view_controls.reset_action

    def reset_layout(self) -> None:
        """Restore the active workspace’s default dock arrangement."""
        if self.dockset.names_of(self.workspace):
            self.layout_states.reset(self.workspace)

    def showEvent(self, event):  # noqa: N802 (Qt)
        super().showEvent(event)
        self.layout_states.shown(self.workspace)

    def set_workspace(self, workspace: str) -> None:
        """Show a workspace if the current page can be left."""
        self.navigation.select(self.workspace, workspace)
        self._update_workspace_menu(workspace=self.workspace)

    def _highlight_workspace(self, workspace):
        self.ws_buttons[workspace].setChecked(True)

    def _may_enter_workspace(self, workspace):
        return workspace != "mark" or not self.read_only

    def _leave_workspace(self, workspace):
        if workspace == "mark" and self.mark_host is not None:
            if not self.mark_host.confirm_leave():
                return False
        if self.layout_states.ready and self.dockset.names_of(workspace):
            self.dockset.save(workspace)
        return True

    def _activate_workspace(self, workspace, *, changed):
        self.layout_states.activate(workspace)
        if workspace != "mark":
            self.mark_path.hide()
        self.workspace = workspace
        self.keys.select(workspace)
        self.frame_label.setVisible(workspace == "mark")
        if changed:
            self.statusBar().clearMessage()
        self._highlight_workspace(workspace)

    def _enter_register(self, *, changed):
        self.pages.setCurrentWidget(self.view3d)
        if not self.layout_states.ready:
            return
        if changed:
            self.layout_states.enter("register")
            self.on_tab()

    def _enter_mark(self, *, changed):
        self.dockset.show_workspace("mark")
        self._show_mark(changed)
        self.mark_path.show()

    def _enter_measure(self, *, changed):
        self.dockset.show_workspace("measure")
        self.pages.setCurrentWidget(self.other_page)
        self.other_page.setText("Measure is not available in the window yet.")
        if changed:
            self.reload_registration()

    def _update_workspace_menu(self, workspace):
        self.view_controls.select(workspace)
        for action in self.mark_project_actions:
            action.setVisible(workspace == "mark")

    def _show_mark(self, changed: bool) -> None:
        first = self.mark_host is None
        if first or changed:
            self.refresh_from_disk(precheck=False)
        if first:
            self._build_mark_page()
        host = self.mark_host
        self.pages.setCurrentWidget(host)
        if first or changed:
            self.layout_states.enter("mark")
            self.layout().activate()
            self.pages.layout().activate()
            if first:
                host.start_project()
            else:
                host.stickers.refresh_marker_rows(reload_disk=True)
        self._show_mark_path()
        self.frame_label.setText("frame: the scan's own (as exported)")

    def _build_mark_page(self):
        from cloudet.gui.mark.host import MarkPage

        page = MarkPage(self)
        self.mark_host = page
        self.pages.addWidget(page)
        self.pages.setCurrentWidget(page)
        self.layout().activate()
        self.pages.layout().activate()
        page.build()
        self.mark_project_actions = page.scan_import.add_project_actions(self.project_menu)
        for name, dock in (("mark_browser", page.browser_dock), ("mark_face", page.uv_dock),
                           ("mark_markers", page.markers_dock)):
            self.dockset.attach(name, dock, workspace="mark", required=True)
            self.view_controls.add_dock(name, dock.windowTitle())

    def _show_mark_path(self) -> None:
        sid = self.mark_host.open_scan or "<id>"
        self.mark_path.setText(f"Mark · scans/{sid}/ · registration/markers.json")

    def _project_changed(self, fields) -> None:
        if self.workspace != "mark" or self.mark_host is None:
            return
        if "mark" in fields:
            self._show_mark_path()
        if "registration" in fields:
            self.mark_host.registration_changed()

    def status(self, msg: str, timeout: int = 0, *, workspace="register") -> None:
        """Show a workspace's message while it is the active page."""
        if not self.closed and self.workspace == workspace:
            show_status(self.statusBar(), msg, timeout)

    def status_now(self, msg: str, *, workspace="register") -> None:
        """Paint immediate feedback without starting another event loop."""
        self.status(msg, workspace=workspace)
        if not self.closed and self.workspace == workspace:
            self.statusBar().repaint()

    def status_message(self, *, workspace="register") -> str:
        """Read the active workspace's status without taking ownership of the bar."""
        return self.statusBar().currentMessage() if self.workspace == workspace else ""

    @property
    def errors(self):
        """Errors issued by window commands."""
        return self.actions.errors

    @property
    def raise_errors(self):
        """Whether to raise command failures after reporting them."""
        return self.actions.raise_errors

    @raise_errors.setter
    def raise_errors(self, enabled):
        self.actions.raise_errors = enabled

    def guard(self, fn, *, workspace=None, completing=False) -> bool:
        """Run a user command through the window's shared error reporter."""
        if workspace == "mark":
            if self.mark_edit_active() and not completing:
                self.mark_host.notice_mark_input()
                return False
            with self.job_queue.editing(), self.mark_host.rendering_held():
                return self.actions.run(fn, status_line=self.mark_host.status, completing=completing)
        return self.actions.run(fn)

    def ask_open_file(self, title: str, filters: str) -> str:
        """A file to read ("" when none is chosen); tests answer it."""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(self, title, str(self.project_root or ""), filters)
        return path

    def ask_open_files(self, title: str, filters: str) -> list[str]:
        from PySide6.QtWidgets import QFileDialog

        paths, _ = QFileDialog.getOpenFileNames(self, title, str(self.project_root or ""), filters)
        return paths

    def run_dialog(self, dlg) -> int:
        """Every dialog of the new window goes through here (tests answer it)."""
        return dlg.exec()

    def prepare_project_close(self) -> Callable[[], None] | None:
        """Ask how to handle edits, leaving them intact until the decision is applied."""
        return (lambda: None) if self.mark_host is None else self.mark_host.prepare_leave(closing=True)

    def capture_register_layout(self):
        """Carry the active Register arrangement to a successor window."""
        if self.workspace == "register":
            return self.dockset.capture()
        return None

    def closeEvent(self, event):  # noqa: N802 (Qt's name)
        """Confirm edits before ending the current window's work."""
        if not self.closed and self.mark_host is not None:
            accepted = False

            def confirm():
                nonlocal accepted
                accepted = self.mark_host.confirm_leave(closing=True)

            if not self.guard(confirm) or not accepted:
                event.ignore()
                return
        self.finish_project_close()
        super().closeEvent(event)

    def finish_project_close(self, *, keep_layout: bool = True) -> None:
        """Stop all workers, close the views, and release the open project."""
        if self.closed:
            return
        from cloudet.gui.common.workers import Worker

        if keep_layout and self._layout_ready and self.dockset.names_of(self.workspace):
            self.dockset.save(self.workspace)
        if self.name_rules_dialog is not None:
            self.name_rules_dialog.reject()
        self.closed = True
        self.keys.select(None)
        workers = self.findChildren(Worker)  # the jobs (Pre-check, Adjust, Check) among them
        for w in workers:
            w.stop()
        if self.mark_host is not None:
            self.mark_host.finish_background()
        for w in workers:
            w.wait()
        if self.mark_host is not None:
            self.mark_host.plotter.close()
        self.face_review.review.zoom.close()
        if self.view3d.plotter is not None:
            self.view3d.plotter.close()
        self.dockset.close_floating()
        self.release_presence()

    def release_presence(self):
        """Release this window's record of the open project."""
        self._project_presence.close()


def run(project_dir: str | None, *, cloud_path: str | None = None) -> int:
    from cloudet.gui.common.icons import app_icon
    from cloudet.gui.common.qt_helpers import install_qt_message_filter

    app = QApplication.instance() or QApplication(sys.argv[:1])
    install_qt_message_filter()
    app.setWindowIcon(app_icon())
    projects = ProjectWindows(NewWindow)
    projects.start(project_dir, cloud_path=cloud_path)
    try:
        return app.exec()
    finally:
        if projects.current.project_root is not None:
            projects.current.release_presence()
