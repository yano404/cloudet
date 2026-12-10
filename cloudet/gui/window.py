"""Show and coordinate the workspaces of a single project."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

from cloudet.data.presence import ProjectPresence
from cloudet.data.project_state import ProjectState
from cloudet.gui.common.frame import (
    CARD_STYLE, DOCK_SEPARATOR_STYLE, ViewMenu, WindowToolbar, WorkspaceLayout, WorkspaceNavigation,
    WorkspacePages,
)
from cloudet.gui.common.messages import WindowActions, show_status
from cloudet.gui.common.viewport import View3D
from cloudet.gui.common.job_commands import JobCommands
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.register.commands import RegistrationCommands
from cloudet.gui.register.name_rules import NameRules
from cloudet.gui.register.panes import RegisterPanes

__all__ = ["NewWindow", "run"]

class NewWindow(ProjectFiles, RegistrationCommands, NameRules, RegisterPanes, JobCommands, QMainWindow):
    def __init__(self, project_dir: str | Path):
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            # Offscreen Qt cannot reparent native siblings when a dock floats.
            QCoreApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
        super().__init__()
        self.closed = False
        self.workspace = "register"
        self.mark_host = None
        self.name_rules_dialog = None
        self.actions = WindowActions(self, self.status, self._mark_action_in_progress)
        self.project_state = ProjectState()
        self.project_state.subscribe(self._project_changed)
        self._project_presence = ProjectPresence()
        self.precheck_result = None  # the last Pre-check (cloudet.registration.precheck.PreCheck)
        self.precheck_key = None  # what it was computed for (settings and inputs)
        self.precheck_before = None  # the Pre-check before it (for other settings or inputs)
        self.jobs: dict = {}  # "precheck" | "adjust" | "check" -> its running worker
        self._deferred_finishes = []
        self._mark_commands = 0
        self.face_cache: dict = {}  # the overlaps' faces found by Pre-check (they depend on the ICP result only)
        self.face_d_cache: dict = {}  # a face's d from the ICP's 2 mm points, per ICP result, face and placement
        self._queued: dict = {}  # a job asked again while it ran: (fn, done) run after it
        self.setWindowTitle("cloudet (new window)")
        self.resize(1240, 700)
        self.setStyleSheet(CARD_STYLE + DOCK_SEPARATOR_STYLE)

        from cloudet.gui.common.docks import DockSet

        toolbar = WindowToolbar(self, self._select_workspace)
        self.ws_group, self.ws_buttons = toolbar.group, toolbar.buttons
        self.mark_path, self.run_label, self.frame_label = toolbar.mark_path, toolbar.solution, toolbar.frame
        self.view3d = View3D(self)
        self.pages = WorkspacePages()
        self.other_page = QLabel("")
        self.other_page.setAlignment(Qt.AlignCenter)
        self.other_page.setWordWrap(True)
        self.pages.addWidget(self.view3d)
        self.pages.addWidget(self.other_page)
        self.setCentralWidget(self.pages)
        self.dockset = DockSet(self)
        self._build_register()
        self.layout_states = WorkspaceLayout(self, self.dockset, self.REGISTER_LAYOUT)
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
            {"mark": self._enter_mark, "register": self._enter_register, "measure": self._enter_measure},
        )
        self._build_view_menu()
        self.statusBar().showMessage("Ready")
        self._layout_ready = False
        self.open_project(project_dir)
        self.layout_states.initialize(self.workspace)
        self._layout_ready = True
        self.set_workspace(self.workspace)

    def _select_workspace(self, workspace):
        self.guard(lambda: self.set_workspace(workspace))

    REGISTER_LAYOUT = {
        "areas": {"left": ["browser"], "right": ["registration"],
                  "bottom": ["observations", "review", "precheck", "compare"]},
        "sizes": {"browser": (300, None), "registration": (300, None), "observations": (None, 300)},
    }

    MENU_TITLES = {"browser": "Browser", "observations": "Observations", "review": "Review",
                   "precheck": "Pre-check", "compare": "Compare", "registration": "Registration"}

    def _build_view_menu(self) -> None:
        self.project_menu = self.menuBar().addMenu("Project")
        self.rules_action = self.project_menu.addAction("Name rules…")
        self.rules_action.triggered.connect(lambda: self.guard(self.edit_name_rules))
        self.mark_menu_actions = []
        controls = ViewMenu(self, self.dockset, self.MENU_TITLES, lambda: self.guard(self.reset_layout))
        self.view_menu, self.menu_actions = controls.menu, controls.actions
        self.layout_separator, self.reset_layout_action = controls.separator, controls.reset_action

    def reset_layout(self) -> None:
        """Restore the active workspace’s default dock arrangement."""
        if self.workspace == "mark" and self.mark_host is not None:
            self.mark_host.workspace_panel.reset_layout()
            return
        self.layout_states.reset("register")
        self.dockset.show_workspace(self.workspace)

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
            self.mark_host.workspace_panel.save_current_layout()
            self.mark_host.workspace_panel.hide_floating()
            self.mark_host.activate_shortcuts(False)
        if workspace == "register" and self.layout_states.ready:
            self.dockset.save(workspace)
        return True

    def _activate_workspace(self, workspace, *, changed):
        self.layout_states.activate(workspace)
        if workspace != "mark":
            self.mark_path.hide()
        self.workspace = workspace
        self.frame_label.setVisible(workspace == "mark")
        if changed:
            self.statusBar().clearMessage()
        self._highlight_workspace(workspace)

    def _enter_register(self, *, changed):
        self.pages.setCurrentWidget(self.view3d)
        if not self.layout_states.ready:
            return
        if changed and not self.layout_states.restore("register"):
            self.layout_states.arrange("register")
        self.dockset.show_workspace("register")
        if changed:
            self.on_tab()

    def _enter_mark(self, *, changed):
        self.dockset.show_all(False)
        self._show_mark(changed)
        self.mark_path.show()

    def _enter_measure(self, *, changed):
        self.dockset.show_all(False)
        self.pages.setCurrentWidget(self.other_page)
        self.other_page.setText("Measure is not available in the window yet.")
        if changed:
            self.reload_registration()

    def _update_workspace_menu(self, workspace):
        for name, action in self.menu_actions.items():
            action.setVisible(self.dockset.workspace_of[name] == workspace)
        self.view_menu.setEnabled(workspace in ("mark", "register"))
        for action in self.mark_menu_actions:
            action.setVisible(workspace == "mark")
        if self.mark_host is not None:
            for action in self.mark_host.project_menu.actions():
                action.setVisible(workspace == "mark")

    def _show_mark(self, changed: bool) -> None:
        first = self.mark_host is None
        if first:
            from cloudet.gui.mark.host import MarkHost

            self.mark_host = MarkHost(self)
            self.pages.addWidget(self.mark_host)
            self.pages.setCurrentWidget(self.mark_host)
            self.layout().activate()
            self.pages.layout().activate()
            self.mark_host.build()
            for action in self.mark_host.project_menu.actions():
                self.project_menu.addAction(action)
            for dock in self.mark_host.workspace_panel.docks:
                action = dock.toggleViewAction()
                self.view_menu.insertAction(self.layout_separator, action)
                self.mark_menu_actions.append(action)
        host = self.mark_host
        self.pages.setCurrentWidget(host)
        if first or changed:
            self.layout().activate()
            self.pages.layout().activate()
            host.layout().activate()
            default_layout = not host.workspace_panel.restore_workspace_layout("mark")
            if default_layout:
                host.workspace_panel.arrange_workspace()
            host.workspace_panel.bring_back_lost()
            if first:
                host.workspace_panel.settle_layout(restore=not default_layout)
            else:
                host.layout().activate()
            self.reload_registration()
            if first:
                host.start_project()
                host.workspace_panel.settle_layout(restore=not default_layout)
            else:
                host.reload_registration()
                host.scans_panel.refresh_marker_rows(reload_disk=True, clouds=False)
        host.activate_shortcuts(True)
        self._show_mark_path()
        self.frame_label.setText("frame: the scan's own (as exported)")

    def _show_mark_path(self) -> None:
        sid = self.mark_host.open_scan or "<id>"
        self.mark_path.setText(f"Mark · scans/{sid}/ · registration/markers.json")

    def _project_changed(self, fields) -> None:
        if "mark" in fields and self.workspace == "mark" and self.mark_host is not None:
            self._show_mark_path()

    def status(self, msg: str, timeout: int = 0) -> None:
        # Register jobs can finish after the user has switched to another page.
        if self.workspace == "register":
            show_status(self.statusBar(), msg, timeout)

    def status_now(self, msg: str) -> None:
        self.status(msg)
        if self.workspace == "register":
            self.statusBar().repaint()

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

    def guard(self, fn, *, busy: bool = False) -> bool:
        """Run a user command through the window's shared error reporter."""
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

    def closeEvent(self, ev):  # noqa: N802 (Qt's name)
        """As the old window closes: no result is wanted any more, every worker (a child of the window) is
        asked to stop, then waited for — a QThread destroyed while running aborts the process. Compute overlaps
        stops after the pair it is on (the pairs done are kept, as its Cancel does)."""
        from cloudet.gui.common.workers import Worker

        if self.mark_host is not None and not self.closed:
            accepted = False

            def confirm():
                nonlocal accepted
                accepted = self.mark_host.confirm_leave(closing=True)

            if not self.guard(confirm) or not accepted:
                ev.ignore()
                return
        if self.workspace == "register" and getattr(self, "_layout_ready", False):
            self.dockset.save(self.workspace)  # the next window opens with this layout (floating docks' places too)
        if self.workspace == "mark" and self.mark_host is not None:
            self.mark_host.workspace_panel.save_current_layout()
        if self.name_rules_dialog is not None:
            self.name_rules_dialog.reject()
        self.closed = True
        workers = self.findChildren(Worker)  # the jobs (Pre-check, Adjust, Check) among them
        for w in workers:
            w.stop()
        if self.mark_host is not None:
            self.mark_host.finish_background()
        for w in workers:
            w.wait()
        if self.mark_host is not None:
            self.mark_host.plotter.close()
            self.mark_host.workspace_panel.hide_floating()
        self.face_review.review.zoom.close()
        if self.view3d.plotter is not None:
            self.view3d.plotter.close()
        self.dockset.close_floating()
        self.release_presence()
        super().closeEvent(ev)

    def release_presence(self):
        """Release this window's record of the open project."""
        self._project_presence.close()


def run(project_dir: str, *, cloud_path: str | None = None) -> int:
    from cloudet.gui.common.icons import app_icon
    from cloudet.gui.common.qt_helpers import install_qt_message_filter

    app = QApplication.instance() or QApplication(sys.argv[:1])
    install_qt_message_filter()
    Path(project_dir).mkdir(parents=True, exist_ok=True)
    icon = app_icon()
    app.setWindowIcon(icon)
    w = NewWindow(project_dir)
    w.setWindowIcon(icon)
    if cloud_path is not None and not w.read_only:
        w.set_workspace("mark")
        w.guard(lambda: w.mark_host.add_cloud_at_startup(Path(cloud_path).expanduser()))
    w.show()
    try:
        return app.exec()
    finally:
        w.release_presence()
