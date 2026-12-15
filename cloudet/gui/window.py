"""Show and coordinate the workspaces of a single project."""

from __future__ import annotations

import sys
from html import escape
from functools import partial
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, QObject, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMainWindow

from cloudet.gui.project_selection import ScanKey
from cloudet.gui.project_state import ProjectState
from cloudet.gui.project_undo import catalogue_fit_after_undo, project_undo_actions, show_current_before_undo
from cloudet.gui.project_workspaces import PROJECT_LAYOUTS, ProjectWorkspaces
from cloudet.gui.common.docks import DockSet
from cloudet.gui.common.catalogue_edits import CatalogueEdits
from cloudet.gui.common.commands import command
from cloudet.gui.common.edit_history import EditHistory
from cloudet.gui.common.appearance import install_appearance
from cloudet.gui.common.frame import (
    ViewMenu, WindowToolbar,
    WorkspaceKeys, WorkspacePages,
)
from cloudet.gui.common.icons import app_icon
from cloudet.gui.common.messages import WindowActions, WindowStatus
from cloudet.gui.common.notices import StatusNotices
from cloudet.gui.common.objects_model import ObjectsModel
from cloudet.gui.common.position_visibility import PositionVisibility
from cloudet.gui.common.preferences import DISPLAY_FIELDS, POINT_SIZE_FIELDS
from cloudet.gui.common.viewport import View3D
from cloudet.gui.common.viewport_sessions import ViewPresentation, ViewportSessions
from cloudet.gui.common.work_indicator import WorkIndicator
from cloudet.gui.common.window_dialogs import WindowDialogs
from cloudet.gui.common.window_lifetime import WindowLifetime
from cloudet.gui.common.workspace_layout import WorkspaceLayout
from cloudet.gui.mark.scene import MarkScene
from cloudet.gui.common.job_queue import JobQueue
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.project_windows import ProjectWindows, add_application_menu, add_project_actions, add_window_menu
from cloudet.register.adjustment_inputs import reference_text
from cloudet.gui.register.commands import RegistrationCommands
from cloudet.gui.register.name_rules import NameRulesEditor
from cloudet.gui.register.panes import RegisterPanes

__all__ = ["ProjectWindow", "run"]

class ProjectWindow(QMainWindow):
    # Side length in Qt pixels of the placed view's orientation marker.
    SCAN_AXES_SIZE = 120

    def __init__(self, project_dir: str | Path, *, projects=None, workspace_layout=None, dialogs=None):
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            # Offscreen Qt cannot reparent native siblings when a dock floats.
            QCoreApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
        install_appearance()
        super().__init__()
        self.lifetime = WindowLifetime(self)
        try:
            self._build_window(projects, workspace_layout, dialogs)
            self._open_project(project_dir)
            self.dock_layout.restore()
            self.set_workspace(self.workspace)
        except BaseException:
            self.finish_project_close(keep_layout=False)
            raise

    @property
    def closed(self):
        """Whether the window has begun releasing its resources."""
        return self.lifetime.closed

    def _build_window(self, projects, workspace_layout, dialogs):
        self.status_line = WindowStatus(self.statusBar())
        self.notice_area = StatusNotices(self.statusBar())
        self.sticker_warning = command(self, "", self._show_sticker_warning,
                                       tip="Show the stickers in 3D. Click one of the red rings to rename it.")
        self.projects = projects if projects is not None else ProjectWindows(type(self), current=self)
        self.preferences = self.projects.preferences
        self.dockset = DockSet(self, PROJECT_LAYOUTS)
        self.lifetime.detach.callback(self.dockset.close_floating)
        self.dock_layout = WorkspaceLayout(self, self.dockset, initial="register",
                                           captured=workspace_layout)
        self.workspaces = ProjectWorkspaces(self)
        self.actions = WindowActions(self, partial(self.status, workspace="register"), lambda: self.job_queue.sequence.busy)
        self.project_state = ProjectState()
        self.lifetime.detach.callback(self.project_state.close)
        self.project_state.subscribe(self._project_changed)
        self.dialogs = WindowDialogs(self, self._project_root) if dialogs is None else dialogs
        self.files = ProjectFiles(self)
        self.lifetime.files.callback(self.files.presence.close)
        self.catalogue_edits = CatalogueEdits(self, catalogue_fit_after_undo)
        self.name_rules = NameRulesEditor(self)
        self.lifetime.detach.callback(self.name_rules.close)
        self.registration = RegistrationCommands(self)
        self.register_panes = RegisterPanes(self)
        self.job_queue = JobQueue(
            self, self.project_state, deliver=partial(self.guard, completing=True),
            closed=lambda: self.closed, changed=self.register_panes.sync_buttons,
            on_input_blocked=self._show_busy, status=self.status_line,
        )
        self.lifetime.jobs.callback(self.job_queue.close)
        self.work_indicator = WorkIndicator(self.statusBar(), self.job_queue.activity)
        self.job_queue.sequence.bind_stop_button(self.work_indicator.stop_button)
        self.setWindowTitle("cloudet")
        self.resize(1240, 700)

        toolbar = self.toolbar = WindowToolbar(self, self.dockset.layouts, self._select_workspace)
        toolbar.show_workspace(self.workspace)
        self.context_label, self.solution_label, self.frame_label = toolbar.context, toolbar.solution, toolbar.frame
        self._assemble_viewport()
        self.objects_model = ObjectsModel(self.project_state, self.placed_view.colour, self)
        self.keys = WorkspaceKeys(self)
        self.lifetime.detach.callback(self.keys.select, None)
        self.pages = WorkspacePages()
        self.pages.addWidget(self.view3d)
        self.setCentralWidget(self.pages)
        self.position_visibility = PositionVisibility(lambda: self.dockset.settings())
        self.workspaces.build(self.mark_view.presentation)
        self._build_view_menu()
        preference_changes = self.preferences.changed.connect(self._preferences_changed)
        self.lifetime.detach.callback(QObject.disconnect, preference_changes)
        self.status_line.show("Ready")

    @property
    def workspace(self):
        """The workspace displayed by this window."""
        return self.dock_layout.workspace

    @property
    def mark_page(self):
        """Editing workspace, once its controls have been built."""
        return self.workspaces.mark_page

    @property
    def measure_page(self):
        """Measurement workspace, once its controls have been built."""
        return self.workspaces.measure_page

    def set_workspace(self, workspace: str) -> None:
        """Show a workspace if the current page can be left."""
        self.navigate(workspace)

    def navigate(self, workspace, pane=None, selection=None):
        """Enter a workspace and reveal a destination after the transition succeeds."""
        def entered():
            self._update_workspace_menu(workspace=self.workspace)
            if pane is not None:
                self.workspaces.reveal(pane, selection)

        self.workspaces.select(workspace, entered)

    def _open_project(self, project_dir):
        if not self.files.open_project(project_dir):
            self.toolbar.commands["mark"].setEnabled(False)
            self.rules_action.setEnabled(False)
            return
        editable = not self.files.read_only
        self.toolbar.commands["mark"].setEnabled(editable)
        self.rules_action.setEnabled(editable)
        self.setWindowTitle(f"cloudet - {self.project_state.view.root.name}")
        self.placed_view.clear_project()
        self.set_workspace(self.workspace)
        self.register_panes.on_tab()
        if self.workspace == "register":
            self.register_panes.precheck.after_reload()

    def _assemble_viewport(self):
        placed = ViewPresentation(show_caption=True, axes_options={"interactive": False, "label_size": (0.32, 0.14)},
                                  axes_size=self.SCAN_AXES_SIZE, receive_mark=self._receive_mark)
        self.view3d = View3D(axes_options=placed.axes_options, axes_size=placed.axes_size,
                             receive_mark=placed.receive_mark)
        self.lifetime.views.callback(self.view3d.close_canvas)
        self.view_sessions = ViewportSessions(self.view3d, placed)
        self.lifetime.views.callback(self.view_sessions.close)
        self.mark_view = MarkScene(self.view3d, self.view_sessions, partial(self.guard, workspace="mark"))
        self.placed_view = self.workspaces.bind_viewport(placed)

    def _receive_mark(self, command):
        if not self.closed:
            self.guard(command)

    def _select_workspace(self, workspace):
        self.guard(lambda: self.set_workspace(workspace))

    def _build_view_menu(self) -> None:
        self.settings_action = add_application_menu(self, self.projects)
        self.project_menu = self.menuBar().addMenu("File")
        self.project_actions = add_project_actions(self.project_menu, self.projects)
        self.workspaces.install_file_commands(self.project_menu)
        self.project_menu.setToolTipsVisible(True)
        self.edit_history = EditHistory(self, project_undo_actions(self), partial(show_current_before_undo, self))
        self.view_controls = ViewMenu(self, self.dockset, lambda: self.guard(self.reset_layout))
        add_window_menu(self)
        self._update_workspace_menu(self.workspace)

    def _preferences_changed(self, changed):
        if self.closed:
            return
        if self.mark_page is not None:
            self.mark_page.preferences_changed(changed)
        if changed.intersection(DISPLAY_FIELDS):
            self.placed_view.refresh_display()
            if self.measure_page is not None:
                self.measure_page.viewport.placed.refresh_display()
        if changed.intersection(POINT_SIZE_FIELDS):
            self.register_panes.face_review.refresh_point_sizes()

    def reset_layout(self) -> None:
        """Restore the active workspace’s default dock arrangement."""
        self.dock_layout.reset(available=self.workspaces.available_panes(self.workspace))
        if self.workspace == "measure" and self.measure_page is not None:
            self.measure_page.choose_stage(self.measure_page.stage)

    def showEvent(self, event):  # noqa: N802 (Qt)
        super().showEvent(event)
        self.dock_layout.shown()

    def _update_workspace_menu(self, workspace):
        self.view_controls.select(workspace, available=self.workspaces.available_panes(workspace))
        editable = self.project_state.view.root is not None and not self.files.read_only
        self.workspaces.enable_file_commands(workspace, editable=editable)

    def _project_changed(self, fields) -> None:
        if fields & {"project", "read_problems"}:
            self._show_read_problems()
        if fields & {"project", "pane_diagnostics"}:
            self.dockset.show_diagnostics(self.project_state.view.pane_diagnostics)
        if fields & {"project", "sticker_warning"}:
            warning = self.project_state.view.sticker_warning
            if warning is not None:
                name = warning.name.replace("&", "&&")
                self.sticker_warning.setText(f"{warning.count} stickers named {name} in {warning.scan}")
            self.notice_area.set_notice_action("stickers", self.sticker_warning if warning is not None else None)
        if "mark" in fields and self.workspace == "mark" and self.mark_page is not None:
            self.mark_page.show_workspace_caption()
        if "registration" in fields:
            self.show_solution_caption()

    def _show_sticker_warning(self):
        warning = self.project_state.view.sticker_warning
        if warning is not None:
            self.guard(partial(self.navigate, "mark", "stickers", ScanKey(warning.scan)))

    def _show_read_problems(self):
        problems = {problem.record: problem.detail for problem in self.project_state.view.read_problems.values()}
        text = "Could not read: " + ", ".join(problems) if problems else ""
        details = "\n".join(f"{name}: {reason}" for name, reason in problems.items())
        self.notice_area.set_notice_text("files", text, details=details)

    def show_solution_caption(self):
        """Show the active solution and, in Measure, the previously used name."""
        doc = self.project_state.view.registration
        name = escape(self.files.active_solution_name())
        previous = self.measure_page.previous_solution_name if self.workspace == "measure" and self.measure_page else None
        suffix = f" (was {escape(previous)})" if previous else ""
        self.solution_label.setText(f"Measure uses: <b>{name}</b>{suffix}")
        frame = reference_text(doc) if doc else "—"
        self.solution_label.setToolTip(f"Measure uses this solution. Frame: {frame}. Choose another in the Solutions tab.")

    def status(self, msg: str, timeout: int = 0, *, workspace, details="", started=None) -> None:
        """Show a workspace's event while it is the active page."""
        if not self.closed and self.workspace == workspace:
            self.status_line.show(msg, timeout, details=details, started=started)

    def status_now(self, msg: str, *, workspace, started=None) -> None:
        """Paint immediate feedback without starting another event loop."""
        if not self.closed and self.workspace == workspace:
            self.status_line.show(msg, started=started, immediate=True)

    def show_owned_status(self, owner, message, *, workspace, immediate=False):
        """Display workspace feedback that the publisher can later clear."""
        if not self.closed and self.workspace == workspace:
            self.status_line.show_owned(owner, message, immediate=immediate)

    def status_message(self, *, workspace) -> str:
        """Read the active workspace's status without taking ownership of the bar."""
        return self.statusBar().currentMessage() if self.workspace == workspace else ""

    def guard(self, fn, *, workspace=None, completing=False) -> bool:
        """Run a user command through the window's shared error reporter."""
        if self.closed:
            return False
        scope = self.workspaces.command_scope(workspace)
        status = partial(self.status, workspace=workspace) if self.workspaces.includes(workspace) else None
        return self.actions.run(fn, status_line=status, scope=scope, completing=completing, on_blocked=self._show_busy)

    def run_steps(self, name, steps, *, workspace, snapshot=None, completed=None):
        """Start a window operation with the page's guard and input revision."""
        if snapshot is None:
            snapshot = lambda: self.project_state.view.input_revision
        self.job_queue.sequence.start(name, steps, snapshot=snapshot,
                                      apply=partial(self.guard, workspace=workspace, completing=True), completed=completed)

    def _show_busy(self):
        self.status_line.show_busy(self.job_queue.sequence.work_title)
        self.statusBar().repaint()

    def _project_root(self):
        return self.project_state.view.root

    def prepare_project_close(self) -> Callable[[], None] | None:
        """Ask how to handle edits, leaving them intact until the decision is applied."""
        return (lambda: None) if self.mark_page is None else self.mark_page.prepare_close()

    def closeEvent(self, event):  # noqa: N802 (Qt's name)
        """Confirm edits before ending the current window's work."""
        if self.job_queue.sequence.request_cancellation(then=self.close):
            event.ignore()
            return
        if not self.closed and self.mark_page is not None:
            accepted = False

            def confirm():
                nonlocal accepted
                complete = self.mark_page.prepare_close()
                if complete is not None:
                    complete()
                    accepted = True

            if not self.guard(confirm) or not accepted:
                event.ignore()
                return
        self.finish_project_close()
        super().closeEvent(event)

    def finish_project_close(self, *, keep_layout: bool = True) -> None:
        """Stop all workers, close the views, and release the open project."""
        self.lifetime.close(self.dock_layout.save if keep_layout else None)


def run(project_dir: str | None, *, cloud_path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    install_appearance()
    app.setWindowIcon(app_icon())
    projects = ProjectWindows(ProjectWindow)
    projects.start(project_dir, cloud_path=cloud_path)
    try:
        return app.exec()
    finally:
        projects.close_settings()
        if projects.current.project_state.view.root is not None:
            projects.current.finish_project_close()
