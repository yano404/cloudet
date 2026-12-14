"""Freeze marker detection and fitting on measured input supplied for verification."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt

from tests.support.register_testbed import open_window
from tests.gui.mark.test_mark_behavior import tree_row
from tests.gui.mark.test_marker_face_behavior import marker_circles, open_candidates, select_region
from tests.support.window_actions import button, table_rows
from tests.support.window_actions import wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture(scope="module")
def measured_input():
    path = os.environ.get("PYTEST_MARKER_REFERENCE")
    if path is None:
        pytest.skip("No measured marker fixture supplied")
    return json.loads(Path(path).read_text())


@contextmanager
def show_measured_face(qtbot, measured_input, trial):
    """Select the reference scan and face in an isolated copy."""
    with open_window(qtbot, Path(measured_input["folders"][trial]), wait_for_register=False) as window:
        window.resize(1240, 790)
        window.toolbar.commands["mark"].trigger()
        mark = window.mark_page
        scan = measured_input["scan"]
        item = tree_row(mark.browser.tree, ("scan", scan))
        mark.browser.tree.setCurrentIndex(item)
        if mark.state.open_scan != scan:
            mark.browser.tree.doubleClicked.emit(item)
        elif not len(mark.state.full_points):
            mark.scans.open_cloud_now(scan)
        wait_for_result(qtbot, lambda: mark.state.open_scan == scan and mark.state.base_display_xyz is not None, timeout=120_000)
        mark.browser.tree.setCurrentIndex(tree_row(mark.browser.tree, ("plane", measured_input["group"], measured_input["plane"])))
        wait_for_result(qtbot, lambda: mark.face.displayed_map is not None and mark.face.features.feat_detect_btn.isEnabled(),
                        timeout=120_000)
        yield mark


def test_matches_measured_candidates(qtbot, measured_input):
    """MK-026: Detect presents the previously measured candidate and its warnings.

    Detection matches measured candidates.
    """
    with show_measured_face(qtbot, measured_input, "candidates") as face:
        dialog, table = open_candidates(qtbot, face, timeout=120_000)
        assert [row[1:] for row in table_rows(table)] == measured_input["records"]["Detect"]["candidates"]
        dialog.reject()


def test_accept_matches_measured_marker(qtbot, measured_input):
    """MK-027: Accepting the measured candidate produces the reference circle."""
    expected = measured_input["records"]["Accept checked"]
    with show_measured_face(qtbot, measured_input, "accept") as face:
        count = len(marker_circles(face))
        dialog, table = open_candidates(qtbot, face, timeout=120_000)
        for row in range(table.model().rowCount()):
            table.model().setData(table.model().index(row, 0), Qt.Checked if row == 0 else Qt.Unchecked, Qt.CheckStateRole)
        button(dialog, "Accept checked").click()
        wait_for_result(qtbot, lambda: len(marker_circles(face)) == count + 1)
        circle = marker_circles(face)[-1]
        np.testing.assert_allclose(circle["center"], expected["center"], rtol=0, atol=1e-8)
        assert circle["diameter_mm"] == expected["diameter_mm"]
        assert circle["status"] == expected["status"]


def test_region_fit_matches_measured_marker(qtbot, measured_input):
    """MK-028: Fitting the measured region reproduces the reference circle."""
    expected = measured_input["records"]["Fit marker in region"]
    with show_measured_face(qtbot, measured_input, "fit") as face:
        count = len(marker_circles(face))
        select_region(qtbot, face, measured_input["region_seed"])
        face.face.fit_region_btn.click()
        wait_for_result(qtbot, lambda: len(marker_circles(face)) == count + 1)
        circle = marker_circles(face)[-1]
        np.testing.assert_allclose(circle["center"], expected["center"], rtol=0, atol=1e-8)
        assert circle["diameter_mm"] == expected["diameter_mm"]
