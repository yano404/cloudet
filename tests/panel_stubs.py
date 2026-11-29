"""Stand-ins for the panels a GUI test leaves out.

Each one implements only the hooks other parts of the window call; a hook a
test needs but a stand-in lacks fails loudly with AttributeError.
"""

from __future__ import annotations


class StandIn:
    def __init__(self, win):
        self.win = win


class RenderStandIn(StandIn):
    """No 3D view (no listener is registered: the view's notifications do nothing)."""

    def sync_view(self):
        pass


class GroupsStandIn(StandIn):
    """No Groups dock."""

    def refresh_tree(self):
        pass

    def update_project_labels(self):
        pass

    def reset_scan_view(self):
        pass

    def _check_groups_fit_cloud(self):
        pass

    def cancel_grid_build(self):
        pass

    def schedule_grid_build(self):
        pass

    def source_cloud_path(self):
        return self.win.cloud_path


class UvStandIn(StandIn):
    def show_uv_for_selection(self):
        pass


class ReductionStandIn(StandIn):
    def fill_bind_combo(self):
        pass

    def enter_scan(self, key):
        return ""

    def enter_project(self):
        return ""

    def faces_changed(self, names):
        pass

    def face_renamed(self, old, new):
        pass

    def reduction_forget_sessions(self):
        pass

    def reduction_unsaved(self):
        return []


class WorkspaceStandIn(StandIn):
    """No workspace bar: Markers / Registration are shown in Register only."""

    def ws_apply_docks(self):
        win = self.win
        register = win.project_root is not None and not win.scans_panel.ms_is_measure()
        for dock in (win.markers_dock, win.registration_dock):
            if dock is not None:
                dock.setVisible(register)

    def title_suffix(self):
        return ""

    def ws_fill_browser(self):
        pass

    def ws_on_project_changed(self):
        pass

    def ws_scan_info(self, sid):
        return ""


class RegistrationStandIn(StandIn):
    def reload_registration(self):
        pass


class AcrossScansStandIn(StandIn):
    """No ACROSS SCANS card."""

    def sync_project(self):
        pass


class ReviewStandIn(StandIn):
    """No Review dock (Register's scan list and face review)."""

    def active(self):
        return False

    def build_scan_list(self, layout):
        pass

    def fill_scan_list(self):
        pass

    def on_workspace(self, workspace):
        pass

    def on_registration_changed(self):
        pass

    def sync_stale(self):
        pass

    focus = None  # the last Registration row shown (show_focus's spec)

    def show_focus(self, spec):
        self.focus = spec


class FacesStandIn(StandIn):
    """No Faces dock."""

    def sync_project(self):
        pass

    def wants_pick(self):
        return False

    def unsaved(self):
        return []

    def on_workspace(self, workspace):
        pass
