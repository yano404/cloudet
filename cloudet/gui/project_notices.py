"""Display persistent notices about the current project."""

from functools import partial

from cloudet.gui.common.commands import command
from cloudet.gui.common.notices import StatusNotices
from cloudet.gui.project_selection import ScanKey


class ProjectNotices:
    """Keep file and sticker notices in step with the project state."""

    def __init__(self, window):
        self.window = window
        self.status = StatusNotices(window.statusBar())
        self.sticker_warning = command(
            window, "", self._reveal_stickers,
            tip="Show the stickers in 3D. Click one of the red rings to rename it.",
        )

    def show_file_problems(self, read_problems):
        """Keep the offending records and their explanations in the status bar."""
        problems = {problem.record: problem.detail for problem in read_problems.values()}
        text = "Could not read: " + ", ".join(problems) if problems else ""
        details = "\n".join(f"{name}: {reason}" for name, reason in problems.items())
        self.status.set_notice_text("files", text, details=details)

    def show_duplicate_stickers(self, warning):
        """Offer to reveal the duplicate stickers in the scan that contains them."""
        if warning is not None:
            name = warning.name.replace("&", "&&")
            self.sticker_warning.setText(f"{warning.count} stickers named {name} in {warning.scan}")
        self.status.set_notice_action("stickers", self.sticker_warning if warning is not None else None)

    def _reveal_stickers(self):
        warning = self.window.project_state.view.sticker_warning
        if warning is not None:
            self.window.guard(partial(self.window.navigate, "mark", "stickers", ScanKey(warning.scan)))
