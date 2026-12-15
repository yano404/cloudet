"""Keep styled controls in step with the application palette."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QLabel, QScrollArea

from cloudet.gui.common.appearance import install_appearance, muted_text


def test_scroll_content_follows_palette(qapp, qtbot):
    original = qapp.palette()
    scroll = QScrollArea()
    qtbot.addWidget(scroll)
    caption = QLabel("Usage", objectName="muted")
    scroll.setWidget(caption)
    install_appearance()
    scroll.show()

    changed = QPalette(original)
    changed.setColor(QPalette.Window, QColor("#282828"))
    changed.setColor(QPalette.Base, QColor("#242424"))
    changed.setColor(QPalette.Text, QColor("#eeeeee"))
    try:
        qapp.setPalette(changed)
        qtbot.waitUntil(lambda: caption.palette().color(QPalette.Window) == changed.color(QPalette.Window))
        assert caption.palette().color(QPalette.WindowText).name() == muted_text(changed).name()
    finally:
        qapp.setPalette(original)
