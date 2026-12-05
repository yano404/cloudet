"""Qt application window entrypoint for cloudet."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from cloudet.project.presence import ProjectPresence
from cloudet.ui.main_window import CloudetAppWindow as _LegacyWindow, exit_without_qt_teardown
from cloudet.ui.icons import app_icon
from cloudet.ui.qt_helpers import install_qt_message_filter

__all__ = ["CloudetAppWindow", "run_cloudet_qt"]


class CloudetAppWindow(_LegacyWindow):
    def __init__(self, project_dir, cloud_path=None):
        super().__init__(project_dir, cloud_path=cloud_path)
        self._project_presence = ProjectPresence()
        self.signals.listen(self.signals.project_changed, self._track_project)
        self._track_project()

    def _track_project(self):
        self._project_presence.open(self.project_root, self._warn_project_open)

    def _warn_project_open(self, text):
        box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    def closeEvent(self, event):  # noqa: N802
        super().closeEvent(event)
        if event.isAccepted():
            self._project_presence.close()


def run_cloudet_qt(project_dir, cloud_path=None):
    install_qt_message_filter()
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("cloudet")
    app.setApplicationDisplayName("cloudet")
    icon = app_icon()
    app.setWindowIcon(icon)
    win = CloudetAppWindow(project_dir, cloud_path=cloud_path)
    win.setWindowIcon(icon)
    win.show()
    code = app.exec()
    win._project_presence.close()
    exit_without_qt_teardown(code)
