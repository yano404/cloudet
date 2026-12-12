"""Open the dialogs that need a project window as their parent."""

from PySide6.QtWidgets import QFileDialog


class WindowDialogs:
    """Keep modal commands and native file pickers on the same window."""

    def __init__(self, window, root):
        self.window = window
        self.root = root

    def open_file(self, title: str, filters: str) -> str:
        """Choose one file to read, returning an empty path on cancellation."""
        path, _ = QFileDialog.getOpenFileName(self.window, title, str(self.root() or ""), filters)
        return path

    def open_files(self, title: str, filters: str) -> list[str]:
        """Choose the files to read."""
        paths, _ = QFileDialog.getOpenFileNames(self.window, title, str(self.root() or ""), filters)
        return paths

    def save_file(self, title: str, destination, filters: str) -> str:
        """Choose the destination to write, returning an empty path on cancellation."""
        path, _ = QFileDialog.getSaveFileName(self.window, title, str(destination), filters)
        return path

    def run(self, dialog) -> int:
        """Run a modal dialog and return the user's decision."""
        return dialog.exec()
