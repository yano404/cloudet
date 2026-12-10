"""The new window's button colours (decided 12-06).

Grey by default. Blue only for an action that writes a file (Save All,
Export markers…) and for a state (Fit marker waiting for a click on the map).
An action that writes nothing (Fit, Apply, Accept checked) is grey however
important it is. The old panels mark their main action blue (``primaryBtn``);
this turns those grey where they run in the new window, and leaves the old
window as it is.
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QPushButton, QWidget

from cloudet.gui.common.widgets import UI_STYLE

__all__ = ["WRITES", "follow_button_colours", "mark_as_writing"]

WRITES = "primaryBtn"
_PLAIN = "secondaryBtn"


def _restyle(button: QPushButton, name: str) -> None:
    if button.objectName() != name:
        button.setObjectName(name)
        button.style().unpolish(button)
        button.style().polish(button)


def mark_as_writing(*buttons: QPushButton) -> None:
    """Blue: these buttons write a file."""
    for button in buttons:
        _restyle(button, WRITES)


def follow_button_colours(root: QWidget, writes: tuple[QPushButton, ...] = ()) -> None:
    """Give ordinary actions a grey style and file writes a blue style.

    Checkable buttons keep their style: their blue shows a state. Buttons with
    another role (dangerBtn, depthArrow, …) keep theirs.
    """
    if isinstance(root, QDialog):
        # A separate window does not necessarily inherit the dock's styles.
        root.setStyleSheet(root.styleSheet() + UI_STYLE)
    keep = set(writes)
    mark_as_writing(*writes)
    for button in root.findChildren(QPushButton):
        if button in keep or button.isCheckable():
            continue
        # Only the blue role and unstyled (native) buttons become grey. Other
        # roles keep their own look and meaning: the red Delete (dangerBtn),
        # the depth candidate arrows (depthArrow) and so on.
        if button.objectName() in (WRITES, ""):
            _restyle(button, _PLAIN)
