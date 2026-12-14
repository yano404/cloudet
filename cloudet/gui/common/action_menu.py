"""Present context commands beside the indicated geometry."""

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu

from .commands import command


def action_menu(parent, position, commands):
    """Display the available commands at a screen position."""
    if not commands:
        return None
    menu = QMenu(parent)
    menu.setToolTipsVisible(True)
    for entry in commands:
        if isinstance(entry, QAction):
            menu.addAction(entry)
        else:
            title, run, *details = entry
            action = command(menu, title, run, tip=details[0] if details else "")
            menu.addAction(action)
    menu.aboutToHide.connect(menu.deleteLater)
    menu.popup(position)
    return menu
