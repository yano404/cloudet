"""Share the chosen overlap between the network, diagnostic rows and 3D."""

import numpy as np
import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtTest import QTest

from cloudet.gui.project_selection import ObservationKey, OverlapKey
from tests.support.register_testbed import adjusted_template, overlap_root, overlap_window
from tests.support.window_actions import screen_point, tab, wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def network(qtbot, overlap_window):
    window = overlap_window
    panes = window.register_panes
    connection = panes.summary.connections
    wait_for_result(qtbot, lambda: bool(connection.diagram.edges))
    panes.summary.widget.ensureWidgetVisible(connection)
    pair = ("a", "b")
    return window, panes, connection, pair


def choose_line(connection, pair):
    position = connection.diagram.link_point(pair).toPoint()
    QTest.mouseClick(connection.diagram, Qt.LeftButton, pos=position)


def test_connection_opens_positions_row(qtbot, network):
    """A connection selects its positions row."""
    window, panes, connection, pair = network

    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)

    assert panes.tabs.currentWidget() is panes.scans_tab.page
    item = panes.scans_tab.tree.currentIndex()
    assert tuple(item.data(Qt.UserRole)) == ("overlap", *pair)
    assert panes.scans_tab.tree.isExpanded(item.parent())
    assert window.placed_view.content.scans == pair


def test_positions_row_selects_observation(network):
    """A positions row selects the same observation."""
    window, panes, connection, pair = network
    tab(panes.tabs, "Positions")
    item = panes.scans_tab.items[pair[0], pair]

    panes.scans_tab.tree.setCurrentIndex(item)

    assert panes.table.selected_keys() == [("overlap", *pair)]
    assert "a ↔ b" in connection.note.text()


def test_observation_selects_overlap(qtbot, network):
    """The observation opens the same overlap."""
    window, panes, connection, pair = network
    panes.table.set_kind("ICP overlap")
    window.dockset.raise_("observations")
    table = panes.table.table
    index = table.model().index(0, 1)

    QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualRect(index).center())
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)

    assert panes.scans_tab.current_pair() == pair
    assert "a ↔ b" in connection.note.text()


@pytest.mark.parametrize("device", ["mouse", "keyboard"])
def test_cone_selection_replaces_overlap(qtbot, network, device):
    """A cone selection replaces the overlap."""
    window, panes, connection, pair = network
    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)
    panes.table.set_kind("cone")
    window.dockset.raise_("observations")
    table = panes.table.table
    index = table.model().index(0, 1)
    table.scrollTo(index)

    if device == "mouse":
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualRect(index).center())
    else:
        table.setFocus()
        table.selectionModel().setCurrentIndex(table.model().index(0, 1), QItemSelectionModel.NoUpdate)
        QTest.keyClick(table, Qt.Key_Down)

    chosen = panes.table.selected_keys()
    assert len(chosen) == 1 and chosen[0][0] == "cone"
    assert window.project_state.selection.current == ObservationKey(chosen[0])
    assert window.project_state.selection.first(OverlapKey) is None
    assert panes.scans_tab.tree.currentIndex().data() == "All positions"
    assert "a ↔ b" not in connection.note.text()
    assert window.placed_view.content.label.startswith("All positions")

    panes.scans_tab.refresh()

    assert panes.scans_tab.tree.currentIndex().data() == "All positions"
    assert window.project_state.selection.current == ObservationKey(chosen[0])


def test_exit_positions_skips_late_overview(qtbot, network, monkeypatch):
    """Leaving positions does not draw its overview."""
    window, panes, connection, pair = network
    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)
    original = window.placed_view.show_focus
    scenes = []

    def capture(content, **options):
        if content is not None:
            scenes.append(content.label)
        original(content, **options)

    monkeypatch.setattr(window.placed_view, "show_focus", capture)
    tab(panes.tabs, "Objects")

    assert all(not label.startswith("All positions") for label in scenes)


def test_pair_stays_chosen_across_tabs(network):
    """A tab with no overlap rows keeps the selected pair."""
    window, panes, connection, pair = network
    choose_line(connection, pair)
    tab(panes.tabs, "Settings")
    tab(panes.tabs, "Positions")

    assert window.project_state.selection.first(OverlapKey).matches(pair)


def test_review_selects_same_overlap_face(qtbot, network):
    """Review chooses a face of the same overlap."""
    window, panes, connection, pair = network
    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.scans_tab.overlap_card.details.table.model().rowCount() > 0)
    target = next(mark for mark in window.placed_view.content.targets if mark.key == 0)
    middle = target.points.mean(axis=0)
    point = min(target.points, key=lambda xyz: np.linalg.norm(xyz - middle))
    plotter = window.view3d.plotter

    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, point))
    wait_for_result(qtbot, lambda: panes.face_review.matches_selection)

    assert panes.face_review.what() == f"face A of {pair[0]}–{pair[1]}"
    assert panes.scans_tab.overlap_card.details.table.currentIndex().row() == 0 or panes.scans_tab.overlap_card.details.table.selectionModel().isRowSelected(0)
    assert "face A chosen" in window.view3d.caption.text()



def test_stale_connections_are_disabled(qtbot, network):
    """Previous connections are disabled until precheck finishes."""
    window, panes, connection, pair = network
    panes.precheck.run()

    assert not connection.diagram.isEnabled()
    assert not panes.precheck_view.isEnabled()
    assert "From the previous inputs" in connection.note.text()
    choose_line(connection, pair)
    assert window.project_state.selection.first(OverlapKey) is None
    wait_for_result(qtbot, connection.diagram.isEnabled)


def test_new_overlap_wins_over_late_review(qtbot, overlap_root, monkeypatch):
    """Another overlap at the same positions replaces a late review."""
    from dataclasses import replace
    from threading import Event

    from cloudet.data.scans import load_scans, save_scans
    from cloudet.data.settings import load_settings
    from cloudet.register import overlap_review
    from cloudet.register.overlaps import compute_edges
    from cloudet.register.results import adjust_project
    from tests.support.register_testbed import open_window

    scans = load_scans(overlap_root)
    scans.scans.append(replace(scans.get("b"), id="c"))
    save_scans(overlap_root, scans)
    settings = load_settings(overlap_root).registration
    compute_edges(overlap_root, settings)
    adjust_project(overlap_root, settings)
    started, release = Event(), Event()
    calculate = overlap_review.face_review

    def hold_first(root, look, *arguments, **options):
        result = calculate(root, look, *arguments, **options)
        if look.target == "b":
            started.set()
            assert release.wait(10)
        return result

    monkeypatch.setattr(overlap_review, "face_review", hold_first)
    with open_window(qtbot, overlap_root) as window:
        panes = window.register_panes
        connections = panes.summary.connections
        second = ("a", "c")
        wait_for_result(qtbot, lambda: frozenset(second) in connections.diagram.edges)
        panes.summary.widget.ensureWidgetVisible(connections)
        try:
            choose_line(connections, ("a", "b"))
            wait_for_result(qtbot, lambda: panes.scans_tab.overlap_card.details.table.model().rowCount() > 0)
            panes.scans_tab.overlap_card.details.table.selectRow(0)
            wait_for_result(qtbot, started.is_set)
            choose_line(connections, second)
            assert "a ↔ c" in connections.note.text()
        finally:
            release.set()
        wait_for_result(qtbot, lambda: panes.scans_tab.overlap_card.details.table.model().rowCount() > 0 and "a → c" in panes.scans_tab.overlap_card.details.summary.toolTip())

        panes.scans_tab.overlap_card.details.table.selectRow(0)
        wait_for_result(qtbot, lambda: panes.face_review.matches_selection)
        assert panes.face_review.what() == "face A of a–c"
        assert panes.table.selected_keys() == [("overlap", *second)]
