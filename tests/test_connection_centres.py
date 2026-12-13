"""Show overlap endpoints in the currently displayed placement."""

import numpy as np
import pytest
from PySide6.QtCore import Qt

from cloudet.core.se3 import make_transform
from cloudet.gui.register.overlap_connections import OverlapConnections, projected_centres
from cloudet.register.precheck import OverlapHold, PreCheck


@pytest.fixture
def network():
    centre = (0., 0., 0.)
    return PreCheck(
        True, "", overlaps=[OverlapHold("A", "B", ())],
        scan_centres={"A": centre, "B": (50., 300., 100.)},
        transforms={"A": make_transform(), "B": make_transform()},
    )


def test_projection_uses_x_and_z(network):
    assert projected_centres(network, None) == {"A": (0., 0.), "B": (50., 100.)}


def test_displayed_solution_moves_nodes(qtbot, network):
    graph = OverlapConnections()
    qtbot.addWidget(graph)
    graph.show_result(network)
    before = graph.diagram.node_positions()
    assert before["A"].x() < before["B"].x() and before["A"].y() > before["B"].y()
    moved = np.eye(4)
    moved[:3, 3] = (-100., 0., 0.)

    graph.set_solution({"transforms": {"A": np.eye(4), "B": moved}})

    after = graph.diagram.node_positions()
    assert after["B"].x() < after["A"].x() and after["B"].y() < after["A"].y()


def test_coincident_links_are_selectable(qtbot, network):
    graph = OverlapConnections()
    qtbot.addWidget(graph)
    network.overlaps.append(OverlapHold("A", "C", ()))
    network.transforms["C"] = network.transforms["B"]
    network.scan_centres["C"] = network.scan_centres["B"]
    graph.show_result(network)
    graph.show()

    with qtbot.waitSignal(graph.overlap_chosen, check_params_cb=lambda pair: pair == ("A", "C")):
        qtbot.mouseClick(graph.diagram, Qt.LeftButton, pos=graph.diagram.link_point(("A", "C")).toPoint())


def test_coincident_ends_have_distinct_links(qtbot, network):
    graph = OverlapConnections()
    qtbot.addWidget(graph)
    network.overlaps.extend([OverlapHold("A", "C", ()), OverlapHold("B", "C", ())])
    network.transforms["C"] = network.transforms["B"]
    network.scan_centres = {"A": (10., 0., 40.), "B": (10., 100., 40.), "C": (10., 200., 40.)}
    graph.show_result(network)
    graph.show()
    selected = []
    graph.overlap_chosen.connect(selected.append)

    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    for pair in pairs:
        qtbot.mouseClick(graph.diagram, Qt.LeftButton, pos=graph.diagram.link_point(pair).toPoint())

    assert selected == pairs
