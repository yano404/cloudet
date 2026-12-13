"""Declare the panes that make up the Mark workspace."""

from PySide6.QtCore import Qt

from cloudet.gui.common.docks import Pane, PaneLayout


MARK_LAYOUT = PaneLayout("mark", (
    Pane("mark_browser", "Browser", Qt.LeftDockWidgetArea, width=380, required=True),
    Pane("mark_face", "Plane", Qt.RightDockWidgetArea, width=390, scroll=False, required=True),
    Pane("mark_markers", "Markers of this scan", Qt.BottomDockWidgetArea, height=0.30, scroll=False, required=True),
))


def mark_file_actions(window):
    """Declare the scan commands even while the Mark page is deferred."""
    return (
        ("add_ply_files_action", "Add PLY files…", lambda: window.mark_page.scan_import.add_files()),
        ("add_ply_folder_action", "Add all PLY files in a folder…", lambda: window.mark_page.scan_import.add_folder()),
        ("import_mark_planes_action", "Import single-scan project into a scan…",
         lambda: window.mark_page.scan_import.import_planes()),
    )
