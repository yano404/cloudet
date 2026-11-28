"""cloudet/ui/background.py: real windows that never take the user's focus (CLOUDET_BACKGROUND=1)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QPushButton  # noqa: E402

from cloudet.ui import background  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_nothing_without_the_variable(app, monkeypatch):
    monkeypatch.delenv(background.ENV, raising=False)
    monkeypatch.delenv("QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM", raising=False)
    background.prepare_background()
    assert "QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM" not in os.environ
    assert background.keep_in_background(app) is False
    win = QMainWindow()
    win.show()
    assert not win.testAttribute(Qt.WA_ShowWithoutActivating)
    win.close()


def test_windows_show_without_activating_and_the_policy_is_accessory(app, monkeypatch):
    monkeypatch.setenv(background.ENV, "1")
    monkeypatch.setattr(background.sys, "platform", "darwin")
    monkeypatch.delenv("QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM", raising=False)
    policies, blocks = [], []
    monkeypatch.setattr(background, "_set_activation_policy", policies.append)
    monkeypatch.setattr(background, "_block_activation", lambda: blocks.append(1))  # Cocoa only (e2e)
    background.prepare_background()
    assert os.environ["QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"] == "1"
    assert background.keep_in_background(app) is True and policies == [1] and blocks == [1]
    win, dlg = QMainWindow(), QDialog()
    child = QPushButton("x", win)
    win.show()
    dlg.show()
    assert win.testAttribute(Qt.WA_ShowWithoutActivating) and dlg.testAttribute(Qt.WA_ShowWithoutActivating)
    assert not child.testAttribute(Qt.WA_ShowWithoutActivating)  # only top-level windows
    app.removeEventFilter(app._cloudet_no_activate)
    win.close()
    dlg.close()
