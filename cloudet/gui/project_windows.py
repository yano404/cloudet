"""Choose project folders and replace the active window after its work has ended."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMainWindow

from cloudet.gui.project_state import ProjectState
from cloudet.data.scan_projects import create_empty_project, project_folder
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.messages import WindowActions, WindowStatus
from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.common.preferences_dialog import PreferencesDialog
from cloudet.gui.common.recent_projects import RecentProjects, populate_recent_menu
from cloudet.gui.welcome import WelcomePanel

# Leave room around the project controls at first launch.
_WELCOME_SIZE = (568, 380)


def add_project_actions(menu, projects):
    """Give the File menu the same actions used by the opening buttons."""
    create = menu.addAction("New Project…")
    open_existing = menu.addAction("Open Project…")
    create.triggered.connect(lambda: projects.choose(create=True))
    open_existing.triggered.connect(lambda: projects.choose(create=False))
    recent = menu.addMenu("Open Recent")
    recent.setToolTipsVisible(True)
    recent.aboutToShow.connect(lambda: populate_recent_menu(recent, projects.recent, projects.open_recent))
    menu.addSeparator()
    close = menu.addAction("Close")
    close.setShortcuts(QKeySequence.Close)
    close.triggered.connect(lambda: projects.current.close())
    return create, open_existing


def add_application_menu(window, projects):
    """Install the system Settings shortcut and macOS window commands."""
    menu = window.menuBar().addMenu("Cloudet")
    action = menu.addAction("Settings…")
    action.setMenuRole(QAction.PreferencesRole)
    action.setShortcuts(QKeySequence.Preferences)
    action.triggered.connect(projects.show_settings)
    return action


def add_window_menu(window):
    """Provide standard window management actions."""
    menu = window.menuBar().addMenu("Window")
    minimize = menu.addAction("Minimize")
    minimize.setShortcut(QKeySequence("Ctrl+M"))
    minimize.triggered.connect(window.showMinimized)
    menu.addAction("Zoom", lambda: window.showNormal() if window.isMaximized() else window.showMaximized())


class _WelcomeWindow(QMainWindow):
    def __init__(self, projects):
        super().__init__()
        self.status_line = WindowStatus(self.statusBar())
        self.project_state = ProjectState()
        self.actions = WindowActions(self, self.status_line.show, lambda: False)
        self.setWindowTitle("Cloudet")
        self.resize(*_WELCOME_SIZE)
        self.settings_action = add_application_menu(self, projects)
        self.project_menu = self.menuBar().addMenu("File")
        self.project_actions = add_project_actions(self.project_menu, projects)
        add_window_menu(self)
        self.setCentralWidget(WelcomePanel(self.project_actions, projects.recent, projects.open_recent))


class ProjectWindows:
    """Own the active window and carry startup input until it can be opened."""

    def __init__(self, window_type, *, current=None):
        self._window_type = window_type
        self.current = current
        self.recent = RecentProjects()
        self.preferences = MacPreferences()
        self._settings_dialog = None
        self._startup_cloud = None

    def show_settings(self):
        """Keep one application Settings dialog across project switches."""
        if self._settings_dialog is None:
            dialog = PreferencesDialog(self.preferences, None)
            dialog.setAttribute(Qt.WA_QuitOnClose, False)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.finished.connect(self._settings_closed)
            self._settings_dialog = dialog
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def close_settings(self):
        """Close application preferences when the application is shutting down."""
        if self._settings_dialog is not None:
            self._settings_dialog.close()

    def _settings_closed(self, _result):
        self._settings_dialog = None

    def start(self, folder, *, cloud_path=None):
        """Open the explicit project or the welcome window."""
        self._startup_cloud = cloud_path
        problem = None
        if folder is None:
            window = _WelcomeWindow(self)
        else:
            root = Path(folder).expanduser()
            root.mkdir(parents=True, exist_ok=True)
            try:
                window = self._prepare(root, None, None)
            except UserError as error:
                window = _WelcomeWindow(self)
                problem = error
        self._set_current(window)
        if folder is not None:
            self._open_startup_cloud()
        self.current.show()
        if problem is not None:
            window.actions.show_error(problem)

    def choose_directory(self, title):
        """Ask for a folder through the system directory chooser."""
        return QFileDialog.getExistingDirectory(self.current, title, str(self.current.project_state.view.root or ""))

    def choose(self, *, create):
        """Choose and validate a project folder before replacing the window."""
        current = self.current
        if not getattr(current, "closed", False):
            current.actions.run(lambda: self._choose(create))

    def _choose(self, create):
        chosen = self.choose_directory("New Project" if create else "Open Project")
        if chosen:
            self._open(chosen, create)

    def open_recent(self, folder):
        """Open a remembered folder through the same validation and close confirmation."""
        current = self.current
        if not getattr(current, "closed", False):
            current.actions.run(lambda: self._open_recent(folder))

    def _open_recent(self, folder):
        if not Path(folder).is_dir():
            self.current.status_line.show(f"Folder not found: {folder}")
            return
        self._open(folder, False)

    def _open(self, chosen, create):
        current = self.current
        complete = None
        layout = None
        try:
            root = project_folder(chosen, create=create)
            if current.project_state.view.root is not None:
                if current.project_state.view.root.resolve() == root:
                    return
                complete = current.prepare_project_close()
                if complete is None:
                    return
                layout = current.dock_layout.capture()
            if create:
                create_empty_project(root)
            successor = self._prepare(root, current, layout, workspace="mark" if create else None)
            if complete is not None:
                try:
                    complete()
                except Exception:
                    self._dispose_prepared(successor)
                    raise
        except UserError:
            raise
        except (OSError, ValueError) as error:
            raise UserError(str(error)) from error
        self._replace(current, successor)

    def _prepare(self, root, current, layout, *, workspace=None):
        successor = self._window_type(root, projects=self, workspace_layout=layout)
        try:
            if successor.project_state.view.root is None:
                status = successor.statusBar()
                raise UserError(status.currentMessage() or "The project could not be opened.", details=status.toolTip())
            if current is not None and current.project_state.view.root is not None:
                successor.setGeometry(current.geometry())
                if current.isMaximized():
                    successor.setWindowState(successor.windowState() | Qt.WindowMaximized)
                workspace = workspace or current.workspace
            if workspace is not None and workspace != successor.workspace:
                successor.set_workspace(workspace)
        except Exception:
            self._dispose_prepared(successor)
            raise
        return successor

    @staticmethod
    def _dispose_prepared(window):
        window.finish_project_close(keep_layout=False)
        window.close()
        window.deleteLater()

    def _replace(self, current, successor):
        if current.project_state.view.root is not None:
            current.finish_project_close()
        self._set_current(successor)
        successor.show()
        current.close()
        current.deleteLater()
        self._open_startup_cloud()

    def _set_current(self, window):
        self.current = window
        root = window.project_state.view.root
        if root is not None:
            self.recent.record(root)

    def _open_startup_cloud(self):
        window = self.current
        if self._startup_cloud is not None and window.project_state.view.root is not None and not window.files.read_only:
            path = Path(self._startup_cloud).expanduser()
            self._startup_cloud = None
            window.set_workspace("mark")
            window.guard(lambda: window.mark_page.scan_import.open_startup_cloud(path))
