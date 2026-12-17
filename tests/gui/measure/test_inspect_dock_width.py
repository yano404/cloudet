"""Keep the Inspect Browser usable when a saved operation reveals Timeline."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QItemSelectionModel, QPoint, Qt
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QWidget

from cloudet.data.operations.catalogue_inspection import FIT_SCOPE_LABEL
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.gui.common.docks import DockSet
from cloudet.gui.measure.build_files import BuildFiles
from cloudet.gui.measure.page import MeasurePage
from cloudet.gui.measure.panes import MEASURE_LAYOUT, InspectBrowserWidth
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.measure.timeline_view import TimelineView


@pytest.fixture
def inspect_window(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setAnimated(False)
    scene = QWidget()
    scene.setMinimumSize(320, 240)
    window.setCentralWidget(scene)
    window.workspace = "measure"
    window.view_controls = SimpleNamespace(select=lambda *args, **kwargs: None)
    window.job_queue = SimpleNamespace(latest=lambda *args, **kwargs: None)
    window.dockset = DockSet(window, (MEASURE_LAYOUT,))

    page = MeasurePage(window)
    page.stage = MeasureStage.INSPECT
    page.selection_view = SimpleNamespace(selected_face="right")
    page.faces = SimpleNamespace(record=object())
    page._shown_panes = ()
    files = BuildFiles.__new__(BuildFiles)
    files.recipe_controls = files._recipe_controls()
    page.assembly = SimpleNamespace(file_operations=files, editing_history=False)
    page.timeline = TimelineView(page)

    residuals, review = QWidget(), QWidget()
    residuals.setMinimumSize(314, 190)
    review.setMinimumSize(460, 180)
    panes = dict(browser=QLabel("Housing › Right"), construct=QWidget(),
                 residuals=residuals, review=review, timeline=page.timeline)
    docks = {name: window.dockset.add(f"measure_{name}", widget) for name, widget in panes.items()}
    window.dockset.arrange(MEASURE_LAYOUT, available=page.stage_panes())
    page.inspect_browser_width = InspectBrowserWidth(window.dockset)
    page.show_stage_panes()
    return window, page, docks


def _open(qtbot, window, browser, size, browser_width):
    window.resize(*size)
    window.show()
    qtbot.waitUntil(browser.isVisible)
    QApplication.processEvents()
    window.resizeDocks([browser], [browser_width], Qt.Horizontal)
    qtbot.waitUntil(lambda: browser.width() == browser_width)


def _operations(page, *rows):
    page.timeline.rows = rows
    page.show_stage_panes()


@pytest.mark.parametrize("size,browser_width", [((1240, 700), 452), ((1240, 700), 330), ((1512, 945), 480)])
def test_inspect_timeline_keeps_the_window_size_and_restores_browser(qtbot, inspect_window, size, browser_width):
    window, page, docks = inspect_window
    browser = docks["browser"]
    _open(qtbot, window, browser, size, browser_width)
    assert docks["timeline"].isHidden()

    for _ in range(2):
        _operations(page, "fit")
        qtbot.waitUntil(docks["timeline"].isVisible)
        assert window.size().toTuple() == size
        assert min(browser_width, 330) <= browser.width() <= browser_width
        assert window.centralWidget().height() > docks["timeline"].height()
        files = page.assembly.file_operations
        for button in (files.open_button, files.save_button, page.timeline.current):
            assert button.isVisible()
            assert button.height() >= button.sizeHint().height()
            for point in (QPoint(), button.rect().bottomRight()):
                assert page.timeline.rect().contains(button.mapTo(page.timeline, point))
        instructions = page.timeline.instructions
        assert instructions.height() >= instructions.heightForWidth(instructions.width())
        _operations(page)
        qtbot.waitUntil(docks["timeline"].isHidden)
        assert window.size().toTuple() == size
        qtbot.waitUntil(lambda: browser.width() == browser_width)


def test_undo_keeps_a_manual_browser_resize(qtbot, inspect_window):
    window, page, docks = inspect_window
    browser = docks["browser"]
    _open(qtbot, window, browser, (1240, 700), 452)
    _operations(page, "fit")
    assert browser.width() < 452

    manual = 320
    window.resizeDocks([browser], [manual], Qt.Horizontal)
    qtbot.waitUntil(lambda: browser.width() == manual)
    _operations(page)
    assert browser.width() == manual


def test_floating_and_restoring_the_timeline_keeps_user_dock_sizes(qtbot, inspect_window):
    window, page, docks = inspect_window
    browser, timeline = docks["browser"], docks["timeline"]
    _open(qtbot, window, browser, (1240, 700), 452)
    _operations(page, "fit")
    assert browser.width() < 452

    timeline.setFloating(True)
    assert timeline.isFloating()
    QApplication.processEvents()
    window.resizeDocks([browser], [325], Qt.Horizontal)
    qtbot.waitUntil(lambda: browser.width() == 325)
    restored = window.saveState()
    _operations(page)
    assert browser.width() == 325
    assert timeline.isHidden()

    assert window.restoreState(restored)
    QApplication.processEvents()
    assert timeline.isFloating()
    assert browser.width() == 325
    _operations(page, "redo")
    assert timeline.isVisible()
    assert browser.width() == 325


def test_undo_restores_width_after_showing_a_historical_preview(qtbot, inspect_window):
    window, page, docks = inspect_window
    browser = docks["browser"]
    _open(qtbot, window, browser, (1240, 700), 452)
    _operations(page, "fit")
    assert browser.width() < 452

    page.timeline.preview = object()
    page.show_stage_panes()
    qtbot.waitUntil(docks["review"].isHidden)
    page.timeline.preview = None
    page.show_stage_panes()
    qtbot.waitUntil(docks["review"].isVisible)

    _operations(page)
    qtbot.waitUntil(lambda: browser.width() == 452)


def test_undo_restores_width_when_fit_publishes_timeline_before_the_plots(qtbot, inspect_window):
    window, page, docks = inspect_window
    browser = docks["browser"]
    _open(qtbot, window, browser, (1240, 700), 452)

    record, page.faces.record = page.faces.record, None
    page.show_stage_panes()
    _operations(page, "fit")
    qtbot.waitUntil(docks["timeline"].isVisible)
    assert docks["review"].isHidden()
    assert browser.width() == 452

    page.faces.record = record
    page.show_stage_panes()
    qtbot.waitUntil(lambda: browser.width() < 452)
    assert browser.width() >= 330
    _operations(page)
    qtbot.waitUntil(lambda: browser.width() == 452)


def test_narrow_timeline_operation_can_be_read_and_selected(qtbot, inspect_window, monkeypatch):
    window, page, docks = inspect_window
    browser = docks["browser"]
    _open(qtbot, window, browser, (1240, 700), 452)
    row = SimpleNamespace(number=1, label=FIT_SCOPE_LABEL, target="Housing › Right",
                          value="1,227 points", reason="", status=OperationStatus.APPLIED,
                          operation=SimpleNamespace(identity="region-fit"))
    window.project_state = SimpleNamespace(view=SimpleNamespace(root="project", catalogue=SimpleNamespace(objects=None),
                                                                adjustment_id="current"))
    monkeypatch.setattr("cloudet.gui.measure.timeline_view.measure_timeline",
                        lambda *args, **kwargs: (SimpleNamespace(history_version="fit"), (row,)))
    page.timeline.refresh_timeline()
    table = page.timeline.table
    qtbot.waitUntil(table.isVisible)
    QApplication.processEvents()

    operation = table.model().index(0, 1)
    assert operation.data() == FIT_SCOPE_LABEL
    assert table.columnWidth(1) >= table.fontMetrics().horizontalAdvance(FIT_SCOPE_LABEL)
    hbar = table.horizontalScrollBar()
    assert hbar.maximum() > hbar.minimum()
    first_visible = last_visible = False
    for value in range(hbar.minimum(), hbar.maximum() + 1):
        hbar.setValue(value)
        area = table.visualRect(operation)
        first_visible |= table.viewport().rect().contains(area.topLeft())
        last_visible |= table.viewport().rect().contains(area.topRight())
        if first_visible and last_visible:
            break
    assert first_visible and last_visible
    table.selectionModel().select(operation, QItemSelectionModel.Select | QItemSelectionModel.Rows)
    assert table.selectionModel().isSelected(operation)
