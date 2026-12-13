"""A message with long details fits the screen: a short summary, the details scroll."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QPlainTextEdit  # noqa: E402

from cloudet.gui.common.long_message import LongMessage  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_scrolls_details_in_screen(qapp):
    """Long details scroll inside a window that fits the screen."""
    details = "\n".join(f"scan_{k % 13} G{k}/cir0 S{k:03d} (10% of the ring is off its plane)" for k in range(3000))
    dlg = LongMessage(None, "Export stickers", "189 stickers (27 in 2+ scans); 4 warning(s)", details, ok="Save")
    screen = qapp.primaryScreen().availableGeometry()
    hint = dlg.sizeHint()
    assert hint.height() <= screen.height() and hint.width() <= screen.width()
    assert dlg.findChild(QLabel).text().startswith("189 stickers")
    text = dlg.findChild(QPlainTextEdit)
    assert text.isReadOnly() and text.toPlainText() == details
    buttons = dlg.findChild(QDialogButtonBox)
    assert sorted(b.text() for b in buttons.buttons()) == ["Cancel", "Save"]


def test_no_ok_button_means_information(qapp):
    """Without an ok button it only informs."""
    dlg = LongMessage(None, "Markers not saved", "Fix these first", "a\nb")
    assert [b.text() for b in dlg.findChild(QDialogButtonBox).buttons()] == ["Close"]
    dlg.findChild(QDialogButtonBox).buttons()[0].click()
    assert dlg.result() == QDialog.Rejected
