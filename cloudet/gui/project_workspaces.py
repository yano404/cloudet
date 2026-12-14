"""Coordinate workspace entry, deferred page creation and layout changes."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import partial

from cloudet.gui.common.commands import command
from cloudet.gui.common.frame import WorkspaceEntry, WorkspaceNavigation
from cloudet.gui.project_selection import PlaneKey, ScanKey


from cloudet.gui.mark.panes import MARK_LAYOUT, mark_file_actions
from cloudet.gui.register.panes import REGISTER_LAYOUT, register_file_actions
from cloudet.gui.measure.panes import MEASURE_LAYOUT


PROJECT_LAYOUTS = (MARK_LAYOUT, REGISTER_LAYOUT, MEASURE_LAYOUT)


class ProjectWorkspaces:
    """Own the pages and connect each one to the shared window."""

    def __init__(self, window):
        self.window = window
        self.mark_page = None
        self.measure_page = None
        self.entries = {}
        self.presentations = {}
        self.file_actions = {}

    def bind_viewport(self, placed):
        """Give Register its placed presentation before building its panes."""
        self.presentations.update(register=placed, measure=replace(placed))
        return self._bind_placed("register")

    def build(self, mark_presentation):
        """Install the workspace entry and leave actions."""
        self.presentations["mark"] = mark_presentation
        self.entries = {
            "register": WorkspaceEntry(self.window.view3d, self.window.register_panes.build, self._show_register,
                                       file_actions=register_file_actions(self.window), reveal=self.window.register_panes.reveal),
            "mark": WorkspaceEntry(self.window.view3d, self._build_mark_page, self._show_mark,
                                   file_actions=mark_file_actions(self.window),
                                   leaving=self._leave_mark, command_scope=self._display_edit, reveal=self._reveal_mark),
            "measure": WorkspaceEntry(self.window.view3d, self._build_measure_page, self._show_measure),
        }
        self._create_file_commands()
        self.entries["register"].build()
        prompt = self.window.register_panes.scan_prompt
        self.window.view_sessions.attach_prompt(self.presentations["register"], prompt)
        prompt.hide()
        self.navigation = WorkspaceNavigation(
            self._highlight_workspace, self._activate_workspace, self._may_enter_workspace, self._leave_workspace,
        )

    def _create_file_commands(self):
        for workspace, entry in self.entries.items():
            actions = []
            for attribute, title, run in entry.file_actions:
                action = command(self.window, title, partial(self.window.guard, run, workspace=workspace))
                setattr(self.window, attribute, action)
                actions.append(action)
            if actions:
                self.file_actions[workspace] = actions

    def install_file_commands(self, menu):
        """Place the actions shared by the File menu and workspace controls."""
        for actions in self.file_actions.values():
            menu.addSeparator()
            menu.addActions(actions)

    def enable_file_commands(self, workspace, *, editable):
        """Enable editing only in the active workspace of a writable project."""
        for owner, commands in self.file_actions.items():
            for action in commands:
                action.setEnabled(owner == workspace and editable)
                action.setToolTip("" if owner == workspace else f"Available in the {owner.title()} workspace.")

    def _bind_placed(self, workspace, *, cache=True):
        return self.window.view_sessions.bind_placed(
            self.presentations[workspace], self.window.project_state, self.window.job_queue, workspace=workspace,
            preferences=self.window.preferences,
            can_cache=lambda: cache and not self.window.files.read_only,
            status=partial(self.window.status, workspace=workspace), status_now=partial(self.window.status_now, workspace=workspace),
        )

    def select(self, workspace: str, entered) -> None:
        """Show a workspace if the current page can be left."""
        self.navigation.select(self.window.workspace, workspace, entered)

    def reveal(self, pane, selection):
        """Send the destination to the active workspace's public handler."""
        reveal = self.entries[self.window.workspace].reveal
        if reveal is not None:
            reveal(pane, selection)

    def _reveal_mark(self, pane, selection):
        if pane == "plane" and isinstance(selection, PlaneKey):
            self.mark_page.show_requested_plane(selection.scan, selection.identity)
        elif pane == "stickers" and isinstance(selection, ScanKey):
            self.mark_page.duplicate_stickers.show(selection.identity)

    def _highlight_workspace(self, workspace):
        self.window.toolbar.show_workspace(workspace)

    def _may_enter_workspace(self, workspace):
        return workspace != "mark" or not self.window.files.read_only

    def _leave_workspace(self, workspace, activate):
        leaving = self.entries[workspace].leaving
        if leaving is None:
            activate()
        else:
            leaving(activate)

    def _activate_workspace(self, workspace, *, changed):
        with self.window.view3d.rendering_held():
            entry = self.entries[workspace]
            shown = entry.prepare() if changed else None
            if changed:
                if self.window.workspace == "measure":
                    self.measure_page.leave()
                self.window.dock_layout.save()
                self.window.dock_layout.select(workspace)
                self.window.context_label.hide()
                self.window.frame_label.hide()
                self.window.status_line.clear()
            self.window.keys.select(workspace)
            self.window.view_sessions.select(self.presentations.get(workspace))
            self._highlight_workspace(workspace)
            self.window.pages.setCurrentWidget(entry.widget)
            if shown is not None:
                self.window.dock_layout.restore(available=self.available_panes(workspace))
                shown()
            self.window.toolbar.show_stage_selector(workspace == "measure")
            self.window.show_solution_caption()

    @contextmanager
    def _preparing_workspace(self):
        with self.window.dockset.preparing_panes(), self.window.job_queue.preparing_requests(), ExitStack() as resources:
            yield resources
            resources.pop_all()

    def _install_pane_actions(self, workspace):
        for name in self.window.dockset.names_of(workspace):
            self.window.view_controls.add_dock(name)

    def _show_register(self, _first):
        self.window.register_panes.enter()

    def _build_measure_page(self):
        # Load the survey operations and plots when the workspace is first opened.
        from cloudet.gui.measure.page import MeasurePage

        with self._preparing_workspace() as resources:
            placed = self._bind_placed("measure", cache=False)
            resources.callback(self.window.view_sessions.discard_unmounted_scene, placed)
            page = MeasurePage(self.window)
            resources.callback(page.deleteLater)
            page.prepare_measure_panes(placed)
        self.measure_page = page
        self._install_pane_actions("measure")
        page.attach_measure_state()
        presentation = self.presentations["measure"]
        stages = page.stages
        self.window.toolbar.mount_stage_selector(stages.selector)
        self.window.view_sessions.attach_controls(presentation, stages.view_controls)
        self.window.view_sessions.attach_prompt(presentation, stages.prompt)

    def _show_measure(self, _first):
        self.measure_page.enter()

    def _leave_mark(self, activate):
        if self.mark_page is None:
            activate()
        else:
            self.mark_page.confirm_leave(activate)

    def _show_mark(self, first: bool) -> None:
        page = self.mark_page
        self.window.layout().activate()
        self.window.pages.layout().activate()
        if first:
            page.start_project()
        else:
            self.window.project_state.focus_selected_mark_plane()
            page.stickers.refresh_marker_rows()
        page.show_plane_warnings()
        page.show_workspace_caption()

    def _build_mark_page(self):
        # Load Mark's editing controls when the workspace is first opened.
        from cloudet.gui.mark.page import MarkPage

        with self._preparing_workspace() as resources:
            page = MarkPage(self.window)
            resources.callback(page.deleteLater)
            resources.callback(page.finish_background)
            page.build()
        self.window.lifetime.jobs.callback(page.finish_background)
        self.window.lifetime.views.callback(page.scans.release_clouds)
        self._install_pane_actions("mark")
        page.attach_mark_controls()
        self.mark_page = page

    def available_panes(self, workspace):
        """List current stage panes, or allow every pane of the workspace."""
        return self.measure_page.stage_panes() if workspace == "measure" and self.measure_page is not None else None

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
