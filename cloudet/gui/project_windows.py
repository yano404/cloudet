"""Choose project folders and replace the active window after its work has ended."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMainWindow, QPushButton, QWidget

from cloudet.data.project_state import ProjectState
from cloudet.data.scan_projects import create_empty_project, project_folder
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.messages import WindowActions, show_status

# Leave room around the project controls at first launch.
_WELCOME_SIZE = (640, 400)


def add_project_actions(menu, choose):
    """Give a Project menu the commands used by the opening buttons."""
    create = menu.addAction("New Project…")
    open_existing = menu.addAction("Open Project…")
    create.triggered.connect(lambda: choose(create=True))
    open_existing.triggered.connect(lambda: choose(create=False))
    return create, open_existing


class _WelcomeWindow(QMainWindow):
    def __init__(self, choose):
        super().__init__()
        self.project_state = ProjectState()
        self.actions = WindowActions(self, lambda *_: None, lambda: False)
        self.setWindowTitle("Cloudet")
        self.resize(*_WELCOME_SIZE)
        self.project_menu = self.menuBar().addMenu("Project")
        self.project_actions = add_project_actions(self.project_menu, choose)
        buttons = QWidget(self)
        layout = QHBoxLayout(buttons)
        layout.setAlignment(Qt.AlignCenter)
        for label, action in zip(("New Project", "Open Project"), self.project_actions):
            button = QPushButton(label, buttons)
            button.clicked.connect(action.trigger)
            layout.addWidget(button)
        self.setCentralWidget(buttons)


class ProjectWindows:
    """Own the active window and carry startup input until it can be opened."""

    def __init__(self, window_type, *, current=None):
        self._window_type = window_type
        self.current = current
        self._startup_cloud = None

    def start(self, folder, *, cloud_path=None):
        """Open the explicit project or the welcome window."""
        self._startup_cloud = cloud_path
        if folder is None:
            self.current = _WelcomeWindow(self.choose)
        else:
            root = Path(folder).expanduser()
            root.mkdir(parents=True, exist_ok=True)
            try:
                self.current = self._prepare(root, None, None)
            except UserError as error:
                self.current = _WelcomeWindow(self.choose)
                show_status(self.current.statusBar(), str(error))
            self._open_startup_cloud()
        self.current.show()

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
        if not chosen:
            return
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
                layout = current.dock_layout.capture("register")
            if create:
                create_empty_project(root)
            successor = self._prepare(root, current, layout)
            if complete is not None:
                try:
                    complete()
                except Exception:
                    self._dispose_prepared(successor)
                    raise
        except (OSError, ValueError) as error:
            raise UserError(str(error)) from error
        self._replace(current, successor)

    def _prepare(self, root, current, layout):
        successor = self._window_type(root, projects=self, register_layout=layout)
        if successor.project_state.view.root is None:
            reason = successor.statusBar().currentMessage()
            self._dispose_prepared(successor)
            raise UserError(reason or "The project could not be opened.")
        if current is not None and current.project_state.view.root is not None:
            successor.setGeometry(current.geometry())
            if current.isMaximized():
                successor.setWindowState(successor.windowState() | Qt.WindowMaximized)
        return successor

    @staticmethod
    def _dispose_prepared(window):
        window.finish_project_close(keep_layout=False)
        window.close()
        window.deleteLater()

    def _replace(self, current, successor):
        if current.project_state.view.root is not None:
            current.finish_project_close()
        self.current = successor
        successor.show()
        current.close()
        current.deleteLater()
        self._open_startup_cloud()

    def _open_startup_cloud(self):
        window = self.current
        if self._startup_cloud is not None and window.project_state.view.root is not None and not window.files.read_only:
            path = Path(self._startup_cloud).expanduser()
            self._startup_cloud = None
            window.set_workspace("mark")
            window.guard(lambda: window.mark_page.scan_import.open_startup_cloud(path))
