"""Coordinate workspace entry, deferred page creation and layout changes."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QToolBar

from cloudet.gui.common.frame import WorkspaceEntry, WorkspaceNavigation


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
        "version": 5,
        "areas": {"left": ["measure_browser"],
                  "bottom": ["measure_residuals", "measure_review", "measure_build"]},
        "splits": (("measure_residuals", "measure_review", Qt.Horizontal),),
        "tabs": (),
        "width_groups": ({"measure_residuals": 300, "measure_review": 640},),
        "sizes": {"measure_browser": (270, None), "measure_residuals": (None, 230), "measure_build": (None, 190)},
    },
}


class ProjectWorkspaces:
    """Own the pages and connect each one to the shared window."""

    def __init__(self, window):
        self.window = window
        self.mark_page = None
        self.measure_page = None
        self.measure_stages = None
        self.entries = {}
        self.presentations = {}

    def bind_viewport(self, placed):
        """Give Register its placed presentation before building its panes."""
        self.presentations.update(register=placed, measure=replace(placed))
        return self._bind_placed("register")

    def build(self, mark_presentation):
        """Install the workspace entry and leave actions."""
        self.presentations["mark"] = mark_presentation
        self.entries = {
            "register": WorkspaceEntry(self.window.view3d, self.window.register_panes.build, self._show_register),
            "mark": WorkspaceEntry(self.window.view3d, self._build_mark_page, self._show_mark,
                                   refresh=partial(self.window.files.refresh_from_disk, precheck=False),
                                   leaving=self._leave_mark, command_scope=self._display_edit),
            "measure": WorkspaceEntry(self.window.view3d, self._build_measure_page, self._show_measure,
                                      leaving=self._leave_measure),
        }
        self.entries["register"].build()
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
        )

    def _bind_placed(self, workspace, *, cache=True):
        return self.window.view_sessions.bind_placed(
            self.presentations[workspace], self.window.project_state, self.window.job_queue, workspace=workspace,
            preferences=self.window.preferences,
            can_cache=lambda: cache and not self.window.files.read_only,
            status=partial(self.window.status, workspace=workspace), status_now=partial(self.window.status_now, workspace=workspace),
        )

    def select(self, workspace: str) -> None:
        """Show a workspace if the current page can be left."""
        with self.window.view3d.rendering_held():
            self.navigation.select(self.window.workspace, workspace)

    def _highlight_workspace(self, workspace):
        self.window.ws_buttons[workspace].setChecked(True)

    def _may_enter_workspace(self, workspace):
        return workspace != "mark" or not self.window.files.read_only

    def _leave_workspace(self, workspace):
        leaving = self.entries[workspace].leaving
        if leaving is not None and not leaving():
            return False
        self.window.dock_layout.save()
        return True

    def _activate_workspace(self, workspace, *, changed):
        if changed:
            self.window.dock_layout.select(workspace)
        if workspace != "mark":
            self.window.mark_path.hide()
        self.window.keys.select(workspace)
        self.window.view_sessions.select(self.presentations.get(workspace))
        self.window.frame_label.setVisible(workspace == "mark")
        if changed:
            self.window.status_line.clear()
        self._highlight_workspace(workspace)
        self._show_workspace(self.entries[workspace], changed=changed)
        if self.measure_stages is not None:
            self.measure_stages.setVisible(workspace == "measure")
        self.window.show_solution_caption()

    def _show_workspace(self, entry, *, changed):
        shown = entry.prepare() if changed else None
        self.window.pages.setCurrentWidget(entry.widget)
        if shown is not None:
            self.window.dock_layout.restore()
            shown()

    def _show_register(self, _first):
        self.window.register_panes.enter()

    def _build_measure_page(self):
        # Load the survey operations and plots when the workspace is first opened.
        from cloudet.gui.measure.page import MeasurePage

        self.measure_page = MeasurePage(self.window, self._bind_placed("measure", cache=False))
        presentation = self.presentations["measure"]
        stages = self.measure_page.stages
        toolbar = self.measure_stages = QToolBar("Measure stages", self.window)
        toolbar.setObjectName("measureStages")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.toggleViewAction().setVisible(False)
        toolbar.addWidget(stages)
        self.window.addToolBarBreak(Qt.TopToolBarArea)
        self.window.addToolBar(Qt.TopToolBarArea, toolbar)
        self.window.view_sessions.attach_controls(presentation, stages.view_controls)
        self.window.view_sessions.attach_prompt(presentation, self.measure_page.stages.prompt)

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
        self.window.layout().activate()
        self.window.pages.layout().activate()
        if first:
            page.start_project()
        else:
            page.stickers.refresh_marker_rows(reload_disk=True)
        page.show_plane_warnings()
        self.show_mark_path()
        self.window.frame_label.setText("frame: the scan's own (as exported)")
        self.window.mark_path.show()

    def _build_mark_page(self):
        # Load Mark's editing controls when the workspace is first opened.
        from cloudet.gui.mark.page import MarkPage

        page = MarkPage(self.window)
        self.window.lifetime.jobs.callback(page.finish_background)
        page.build()
        for name, dock in (("mark_browser", page.browser.dock), ("mark_face", page.face.dock),
                           ("mark_markers", page.stickers.dock)):
            self.window.dockset.attach(name, dock, workspace="mark", required=True)
            self.window.view_controls.add_dock(name)
        self.mark_page = page

    def show_mark_path(self) -> None:
        """Show where the open scan stores its Mark data."""
        scan = self.mark_page.state.open_scan
        self.window.mark_path.setText(f"Scan: {scan}" if scan is not None else "Add scans to begin")
        self.window.mark_path.setToolTip(f"scans/{scan}/\nregistration/markers.json" if scan is not None else "")

    def includes(self, workspace):
        """Return whether the workspace has a registered entry."""
        return workspace in self.entries

    def command_scope(self, workspace):
        """Return the display context for commands from this workspace."""
        entry = self.entries.get(workspace)
        return nullcontext if entry is None else entry.command_scope

    @contextmanager
    def _display_edit(self):
        with self.window.job_queue.editing(), self.window.view3d.rendering_held():
            yield
