"""Present context commands beside the indicated geometry."""

from PySide6.QtWidgets import QMenu


def action_menu(parent, position, commands):
    """Display the available commands at a screen position."""
    if not commands:
        return None
    menu = QMenu(parent)
    for name, command in commands:
        action = menu.addAction(name)
        if command is None:
            action.setEnabled(False)
        else:
            action.triggered.connect(lambda _checked=False, invoke=command: invoke())
    menu.aboutToHide.connect(menu.deleteLater)
    menu.popup(position)
    return menu
