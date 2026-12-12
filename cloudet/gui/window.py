"""Show and coordinate the workspaces of a single project."""

from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from html import escape
from functools import partial
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, QObject, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMainWindow

from cloudet.gui.project_state import ProjectState
from cloudet.gui.common.docks import DockSet
from cloudet.gui.common.catalogue_edits import CatalogueEdits
from cloudet.gui.common.edit_history import EditHistory
from cloudet.gui.common.frame import (
    CARD_STYLE, DOCK_SEPARATOR_STYLE, ViewMenu, WindowToolbar, WorkspaceNavigation,
    WorkspaceEntry, WorkspaceKeys, WorkspacePages,
)
from cloudet.gui.common.icons import app_icon
from cloudet.gui.common.qt_helpers import install_qt_message_filter
from cloudet.gui.common.messages import WindowActions, WindowStatus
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
        self.projects = projects if projects is not None else ProjectWindows(type(self), current=self)
        self.preferences = self.projects.preferences
        self.dockset = DockSet(self)
        self.lifetime.detach.callback(self.dockset.close_floating)
        self.dock_layout = WorkspaceLayout(self, self.dockset, self.WORKSPACE_LAYOUTS, initial="register",
                                           captured=workspace_layout)
        self.mark_page = None
        self.measure_page = None
        self._workspace_entries = {}
        self.actions = WindowActions(self, partial(self.status, workspace="register"), lambda: self.job_queue.sequence.busy)
        self.project_state = ProjectState()
        self.lifetime.detach.callback(self.project_state.close)
        self.project_state.subscribe(self._project_changed)
        self.dialogs = WindowDialogs(self, self._project_root) if dialogs is None else dialogs
        self.files = ProjectFiles(self)
        self.lifetime.files.callback(self.files.presence.close)
        self.catalogue_edits = CatalogueEdits(self)
        self.name_rules = NameRulesEditor(self)
        self.lifetime.detach.callback(self.name_rules.close)
        self.registration = RegistrationCommands(self)
        self.register_panes = RegisterPanes(self)
        self.job_queue = JobQueue(
            self, self.project_state, deliver=partial(self.guard, completing=True),
            closed=lambda: self.closed, changed=self.register_panes.sync_buttons,
            on_input_blocked=self._show_busy, status=self.status_line.snapshot,
        )
        self.lifetime.jobs.callback(self.job_queue.close)
        self.work_indicator = WorkIndicator(self.statusBar(), self.job_queue.activity)
        self.setWindowTitle("cloudet")
        self.resize(1240, 700)
        self.setStyleSheet(CARD_STYLE + DOCK_SEPARATOR_STYLE)

        toolbar = WindowToolbar(self, self._select_workspace)
        self.ws_group, self.ws_buttons = toolbar.group, toolbar.buttons
        self.mark_path, self.solution_label, self.frame_label = toolbar.mark_path, toolbar.solution, toolbar.frame
        self._assemble_viewport()
        self.keys = WorkspaceKeys(self)
        self.lifetime.detach.callback(self.keys.select, None)
        self.pages = WorkspacePages()
        self.pages.addWidget(self.view3d)
        self.setCentralWidget(self.pages)
        self.position_visibility = PositionVisibility(lambda: self.dockset.settings())
        self._workspace_entries = {
            "register": WorkspaceEntry(self.view3d, self.register_panes.build, self._show_register),
            "mark": WorkspaceEntry(self.view3d, self._build_mark_page, self._show_mark,
                                   refresh=partial(self.files.refresh_from_disk, precheck=False),
                                   leaving=self._leave_mark, command_scope=self._display_edit),
            "measure": WorkspaceEntry(self.view3d, self._build_measure_page, self._show_measure,
                                      leaving=self._leave_measure),
        }
        self._workspace_entries["register"].build()
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
        )
        self._build_view_menu()
        preference_changes = self.preferences.changed.connect(self._preferences_changed)
        self.lifetime.detach.callback(QObject.disconnect, preference_changes)
        self.status_line.show("Ready")

    @property
    def workspace(self):
        """The workspace displayed by this window."""
        return self.dock_layout.workspace

    def _open_project(self, project_dir):
        if not self.files.open_project(project_dir):
            self.ws_buttons["mark"].setEnabled(False)
            self.rules_action.setEnabled(False)
            return
        editable = not self.files.read_only
        self.ws_buttons["mark"].setEnabled(editable)
        self.rules_action.setEnabled(editable)
        self.setWindowTitle(f"cloudet - {self.project_state.view.root.name}")
        self.placed_view.clear_project()
        self.set_workspace(self.workspace)
        self.register_panes.on_tab()

    def _assemble_viewport(self):
        placed = ViewPresentation(show_caption=True, axes_options={"interactive": False, "label_size": (0.32, 0.14)},
                                  axes_size=self.SCAN_AXES_SIZE, receive_mark=self._receive_mark)
        self.view3d = View3D(axes_options=placed.axes_options, axes_size=placed.axes_size,
                             receive_mark=placed.receive_mark)
        self.lifetime.views.callback(self.view3d.close_canvas)
        self.view_sessions = ViewportSessions(self.view3d, placed)
        self.lifetime.views.callback(self.view_sessions.close)
        self.mark_view = MarkScene(self.view3d, self.view_sessions, partial(self.guard, workspace="mark"))
        self._presentations = {"register": placed, "mark": self.mark_view.presentation, "measure": replace(placed)}
        self.placed_view = self._bind_placed("register")

    def _bind_placed(self, workspace, *, cache=True):
        return self.view_sessions.bind_placed(
            self._presentations[workspace], self.project_state, self.job_queue, workspace=workspace,
            preferences=self.preferences,
            can_cache=lambda: cache and not self.files.read_only,
            status=partial(self.status, workspace=workspace), status_now=partial(self.status_now, workspace=workspace),
        )

    def _receive_mark(self, command):
        if not self.closed:
            self.guard(command)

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
        "measure": {
            "version": 4,
            "areas": {"left": ["measure_browser"], "right": ["measure_card"],
                      "bottom": ["measure_residuals", "measure_review", "measure_build", "measure_dimensions"]},
            "splits": (("measure_residuals", "measure_review", Qt.Horizontal),),
            "tabs": (("measure_build", "measure_dimensions"),),
            "width_groups": ({"measure_residuals": 260, "measure_review": 280},),
            "sizes": {"measure_browser": (300, None), "measure_card": (300, None), "measure_residuals": (None, 220)},
        },
    }

    def _build_view_menu(self) -> None:
        self.settings_action = add_application_menu(self, self.projects)
        self.project_menu = self.menuBar().addMenu("File")
        self.project_actions = add_project_actions(self.project_menu, self.projects)
        self.project_menu.addSeparator()
        self.rules_action = self.project_menu.addAction("Name rules…")
        self.rules_action.triggered.connect(lambda: self.guard(self.name_rules.edit))
        self.project_menu.addSeparator()
        self.add_ply_files_action = self.project_menu.addAction("Add PLY files…", self._add_ply_files)
        self.add_ply_folder_action = self.project_menu.addAction("Add all PLY files in a folder…", self._add_ply_folder)
        self.import_mark_planes_action = self.project_menu.addAction(
            "Import single-scan project into a scan…", self._import_mark_planes,
        )
        self.project_menu.setToolTipsVisible(True)
        self.edit_history = EditHistory(self)
        self.view_controls = ViewMenu(self, self.dockset, lambda: self.guard(self.reset_layout))
        add_window_menu(self)
        self._update_workspace_menu(self.workspace)

    def _add_ply_files(self):
        self.guard(self.mark_page.scan_import.add_files, workspace="mark")

    def _add_ply_folder(self):
        self.guard(self.mark_page.scan_import.add_folder, workspace="mark")

    def _import_mark_planes(self):
        self.guard(self.mark_page.scan_import.import_planes, workspace="mark")

    def _preferences_changed(self, changed):
        if self.closed:
            return
        if self.mark_page is not None:
            self.mark_page.preferences_changed(changed)
        if changed.intersection(DISPLAY_FIELDS):
            self.placed_view.refresh_display()
            if self.measure_page is not None:
                self.measure_page.placed.refresh_display()
        if changed.intersection(POINT_SIZE_FIELDS):
            self.register_panes.face_review.refresh_point_sizes()

    def reset_layout(self) -> None:
        """Restore the active workspace’s default dock arrangement."""
        self.dock_layout.reset()
        if self.workspace == "measure" and self.measure_page is not None:
            self.measure_page.choose_stage(self.measure_page.stage)

    def showEvent(self, event):  # noqa: N802 (Qt)
        super().showEvent(event)
        self.dock_layout.shown()

    def set_workspace(self, workspace: str) -> None:
        """Show a workspace if the current page can be left."""
        with self.view3d.rendering_held():
            self.navigation.select(self.workspace, workspace)
        self._update_workspace_menu(workspace=self.workspace)

    def _highlight_workspace(self, workspace):
        self.ws_buttons[workspace].setChecked(True)

    def _may_enter_workspace(self, workspace):
        return workspace != "mark" or not self.files.read_only

    def _leave_workspace(self, workspace):
        leaving = self._workspace_entries[workspace].leaving
        if leaving is not None and not leaving():
            return False
        self.dock_layout.save()
        return True

    def _activate_workspace(self, workspace, *, changed):
        if changed:
            self.dock_layout.select(workspace)
        if workspace != "mark":
            self.mark_path.hide()
        self.keys.select(workspace)
        self.view_sessions.select(self._presentations.get(workspace))
        self.frame_label.setVisible(workspace == "mark")
        if changed:
            self.status_line.clear()
        self._highlight_workspace(workspace)
        self._show_workspace(self._workspace_entries[workspace], changed=changed)
        self.show_solution_caption()

    def _show_workspace(self, entry, *, changed):
        shown = entry.prepare() if changed else None
        self.pages.setCurrentWidget(entry.widget)
        if shown is not None:
            self.dock_layout.restore()
            shown()

    def _update_workspace_menu(self, workspace):
        available = self.measure_page.stage_panes() if workspace == "measure" and self.measure_page is not None else None
        self.view_controls.select(workspace, available=available)
        editable = self.project_state.view.root is not None and not self.files.read_only
        self.rules_action.setEnabled(workspace == "register" and editable)
        self.rules_action.setToolTip("Available in the Register workspace." if workspace != "register" else "")
        mark_active = workspace == "mark" and editable and self.mark_page is not None
        for action in (self.add_ply_files_action, self.add_ply_folder_action, self.import_mark_planes_action):
            action.setEnabled(mark_active)
            action.setToolTip("" if mark_active else "Available in the Mark workspace.")
        if mark_active:
            self.mark_page.scan_import.sync_actions()

    def _show_register(self, _first):
        self.register_panes.enter()

    def _build_measure_page(self):
        # Load the survey operations and plots when the workspace is first opened.
        from cloudet.gui.measure.page import MeasurePage

        self.measure_page = MeasurePage(self, self._bind_placed("measure", cache=False))
        presentation = self._presentations["measure"]
        self.view_sessions.attach_controls(presentation, self.measure_page.stages)
        self.view_sessions.attach_prompt(presentation, self.measure_page.stages.prompt)

    def _show_measure(self, _first):
        self.measure_page.enter()

    def _leave_mark(self):
        return self.mark_page is None or self.mark_page.confirm_leave()

    def _leave_measure(self):
        if self.measure_page is not None:
            self.measure_page.leave()
        return True

    def _show_mark(self, first: bool) -> None:
        page = self.mark_page
        self.layout().activate()
        self.pages.layout().activate()
        if first:
            page.start_project()
        else:
            page.stickers.refresh_marker_rows(reload_disk=True)
        page.show_plane_warnings()
        self._show_mark_path()
        self.frame_label.setText("frame: the scan's own (as exported)")
        self.mark_path.show()

    def _build_mark_page(self):
        # Load Mark's editing controls when the workspace is first opened.
        from cloudet.gui.mark.page import MarkPage

        page = MarkPage(self)
        self.lifetime.jobs.callback(page.finish_background)
        page.build()
        for name, dock in (("mark_browser", page.browser.dock), ("mark_face", page.face.dock),
                           ("mark_markers", page.stickers.dock)):
            self.dockset.attach(name, dock, workspace="mark", required=True)
            self.view_controls.add_dock(name)
        self.mark_page = page

    def _show_mark_path(self) -> None:
        scan = self.mark_page.state.open_scan
        self.mark_path.setText(f"Scan: {scan}" if scan is not None else "Add scans to begin")
        self.mark_path.setToolTip(f"scans/{scan}/\nregistration/markers.json" if scan is not None else "")

    def _project_changed(self, fields) -> None:
        if "mark" in fields and self.workspace == "mark" and self.mark_page is not None:
            self._show_mark_path()
        if "registration" in fields:
            self.show_solution_caption()

    def show_solution_caption(self):
        """Show the active solution and, in Measure, the previously used name."""
        doc = self.project_state.view.registration
        name = escape(self.files.active_solution_name())
        previous = self.measure_page.previous_solution_name if self.workspace == "measure" and self.measure_page else None
        suffix = f" (was {escape(previous)})" if previous else ""
        self.solution_label.setText(f"Measure uses: <b>{name}</b>{suffix}")
        frame = reference_text(doc) if doc else "—"
        self.solution_label.setToolTip(f"Measure uses this solution. Frame: {frame}. Choose another in the Solutions tab.")
        self.frame_label.setText("frame: the scan's own (as exported)" if self.workspace == "mark" else
                                 f"  frame: {frame}")

    def status(self, msg: str, timeout: int = 0, *, workspace, owner=None, after=None, details="") -> bool:
        """Show a workspace's message while it is the active page."""
        if not self.closed and self.workspace == workspace:
            return self.status_line.show(msg, timeout, owner=owner, after=after, details=details)
        return False

    def status_now(self, msg: str, *, workspace, owner=None, after=None) -> None:
        """Paint immediate feedback without starting another event loop."""
        if self.status(msg, workspace=workspace, owner=owner, after=after):
            self.statusBar().repaint()

    def status_message(self, *, workspace) -> str:
        """Read the active workspace's status without taking ownership of the bar."""
        return self.statusBar().currentMessage() if self.workspace == workspace else ""

    def guard(self, fn, *, workspace=None, completing=False) -> bool:
        """Run a user command through the window's shared error reporter."""
        if self.closed:
            return False
        entry = self._workspace_entries.get(workspace)
        status = partial(self.status, workspace=workspace) if entry is not None else None
        scope = entry.command_scope if entry is not None else nullcontext
        return self.actions.run(fn, status_line=status, scope=scope, completing=completing, on_blocked=self._show_busy)

    def run_steps(self, name, steps, *, workspace, snapshot=None):
        """Start a window operation with the page's guard and input revision."""
        if snapshot is None:
            snapshot = lambda: self.project_state.view.input_revision
        self.job_queue.sequence.start(name, steps, snapshot=snapshot,
                                      apply=partial(self.guard, workspace=workspace, completing=True))

    @contextmanager
    def _display_edit(self):
        with self.job_queue.editing(), self.view3d.rendering_held():
            yield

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
    install_qt_message_filter()
    app.setWindowIcon(app_icon())
    projects = ProjectWindows(ProjectWindow)
    projects.start(project_dir, cloud_path=cloud_path)
    try:
        return app.exec()
    finally:
        projects.close_settings()
        if projects.current.project_state.view.root is not None:
            projects.current.finish_project_close()
