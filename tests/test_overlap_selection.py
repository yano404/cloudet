"""Share the chosen overlap between the network, diagnostic rows and 3D."""

import numpy as np
import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtTest import QTest

from register_testbed import adjusted_template, overlap_root, overlap_window
from window_actions import screen_point, tab, wait_for_result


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
    nodes = connection.diagram.node_positions()
    position = ((nodes[pair[0]] + nodes[pair[1]]) / 2).toPoint()
    QTest.mouseClick(connection.diagram, Qt.LeftButton, pos=position)


def test_a_connection_selects_its_positions_row(qtbot, network):
    window, panes, connection, pair = network

    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)

    assert panes.tabs.currentWidget() is panes.scans_tab.page
    item = panes.scans_tab.tree.currentItem()
    assert tuple(item.data(0, Qt.UserRole)) == ("overlap", *pair)
    assert item.parent().isExpanded()
    assert window.placed_view.content.scans == pair


def test_a_positions_row_selects_the_same_observation(network):
    window, panes, connection, pair = network
    tab(panes.tabs, "Positions")
    item = panes.scans_tab.items[pair[0], pair]

    panes.scans_tab.tree.setCurrentItem(item)

    assert panes.table.selected_keys() == [("overlap", *pair)]
    assert "a ↔ b" in connection.note.text()


def test_the_observation_opens_the_same_overlap(qtbot, network):
    window, panes, connection, pair = network
    panes.table.set_kind("ICP overlap")
    window.dockset.raise_("observations")
    table = panes.table.table
    item = table.item(0, 1)

    QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(item).center())
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)

    assert panes.scans_tab.current_pair() == pair
    assert "a ↔ b" in connection.note.text()


@pytest.mark.parametrize("device", ["mouse", "keyboard"])
def test_a_cone_selection_replaces_the_overlap(qtbot, network, device):
    window, panes, connection, pair = network
    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.scans_tab.look_result is not None)
    panes.table.set_kind("cone")
    window.dockset.raise_("observations")
    table = panes.table.table
    item = table.item(0, 1)
    table.scrollToItem(item)

    if device == "mouse":
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(item).center())
    else:
        table.setFocus()
        table.selectionModel().setCurrentIndex(table.model().index(0, 1), QItemSelectionModel.NoUpdate)
        QTest.keyClick(table, Qt.Key_Down)

    chosen = panes.table.selected_keys()
    assert len(chosen) == 1 and chosen[0][0] == "cone"
    assert window.project_state.selections["observations"] == tuple(chosen)
    assert window.project_state.overlap is None
    assert panes.scans_tab.tree.currentItem().text(0) == "All positions"
    assert "a ↔ b" not in connection.note.text()
    assert window.placed_view.content.label.startswith("All positions")


def test_leaving_positions_does_not_draw_its_overview(qtbot, network, monkeypatch):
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


def test_review_chooses_a_face_of_the_same_overlap(qtbot, network):
    window, panes, connection, pair = network
    choose_line(connection, pair)
    wait_for_result(qtbot, lambda: panes.card_table.rowCount() > 0)
    target = next(mark for mark in window.placed_view.content.targets if mark.key == 0)
    middle = target.points.mean(axis=0)
    point = min(target.points, key=lambda xyz: np.linalg.norm(xyz - middle))
    plotter = window.view3d.plotter

    QTest.mouseClick(plotter, Qt.LeftButton, pos=screen_point(plotter, point))
    wait_for_result(qtbot, lambda: panes.face_review.current)

    assert panes.face_review.what() == f"face A of {pair[0]}–{pair[1]}"
    assert panes.card_table.currentRow() == 0 or panes.card_table.item(0, 0).isSelected()
    assert "face A chosen" in window.view3d.caption.text()



def test_previous_connections_are_disabled_until_precheck_finishes(qtbot, network):
    window, panes, connection, pair = network
    panes.precheck.run()

    assert not connection.diagram.isEnabled()
    assert not panes.precheck_view.isEnabled()
    assert "From the previous inputs" in connection.note.text()
    choose_line(connection, pair)
    assert window.project_state.overlap is None
    wait_for_result(qtbot, connection.diagram.isEnabled)


def test_another_overlap_at_the_same_positions_replaces_a_late_review(qtbot, overlap_root, monkeypatch):
    from dataclasses import replace
    from threading import Event

    from cloudet.data.scans import load_scans, save_scans
    from cloudet.data.settings import load_settings
    from cloudet.register import overlap_review
    from cloudet.register.overlaps import compute_edges
    from cloudet.register.results import adjust_project
    from register_testbed import open_window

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
            wait_for_result(qtbot, lambda: panes.card_table.rowCount() > 0)
            panes.card_table.selectRow(0)
            wait_for_result(qtbot, started.is_set)
            choose_line(connections, second)
            assert "a ↔ c" in connections.note.text()
        finally:
            release.set()
        wait_for_result(qtbot, lambda: panes.card_table.rowCount() > 0 and "a → c" in panes.card.toolTip())

        panes.card_table.selectRow(0)
        wait_for_result(qtbot, lambda: panes.face_review.current)
        assert panes.face_review.what() == "face A of a–c"
        assert panes.table.selected_keys() == [("overlap", *second)]
