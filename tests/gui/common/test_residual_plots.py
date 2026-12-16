"""Keep residual plot labels tied to the data currently displayed."""

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.common.residual_plots import ResidualPlots
from cloudet.gui.measure.residual_view import ResidualView
from cloudet.measure.face_residuals import FaceResiduals


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def add_widget(qapp):
    widgets = []
    yield widgets.append
    for widget in widgets:
        widget.close()
        widget.deleteLater()


def _histogram(n_used=3):
    return {"counts": [1, 2] if n_used else [0, 0], "n_used": n_used,
            "edges_mm": [-0.2, 0, 0.2], "threshold_mm": 0.2, "mad_mm": 0.025}


def _items(histogram):
    return [item for item in histogram.items if isinstance(item, (pg.BarGraphItem, pg.InfiniteLine))]


@pytest.mark.parametrize("action, message", [
    ("missing", "no points in selection"),
    ("empty", "no points in selection"),
    ("region", "Counting region points …"),
    ("full", "no data"),
])
def test_clearing_a_histogram_removes_its_previous_description(add_widget, action, message):
    plots = ResidualPlots(None, None, 0.2, preferences=MacPreferences(), histogram_beside=True)
    add_widget(plots.widget)
    plots.draw_map({"mean": [[0.07]], "u_edges": [0, 1], "v_edges": [0, 1], "vlim_mm": 0.2},
                   "Face", keep_zoom=False)
    image, = [item for item in plots.map.items if isinstance(item, pg.ImageItem)]
    plots.draw_histogram(_histogram(), vlim_um=200, mad_um=25, scope="face")
    assert plots.histogram.titleLabel.text == "histogram"
    assert plots.histogram.toolTip() == "face  ·  ±200 µm  ·  mad 25 µm"
    assert len(_items(plots.histogram)) == 4

    if action == "region":
        plots.clear_histogram(message)
    elif action == "full":
        plots.clear()
    else:
        plots.draw_histogram(None if action == "missing" else _histogram(n_used=0),
                             vlim_um=50, mad_um=0, scope="region")

    assert plots.histogram.titleLabel.text == message
    assert not plots.histogram.toolTip()
    assert not _items(plots.histogram)
    assert (image.image is None) == (action == "full")


def _residuals(mean, residual, *, has_scan_residuals):
    points = np.array([-residual, 0, residual]) if has_scan_residuals else np.empty(0)
    return FaceResiduals(np.array([[mean]]), np.array([0., 1.]), np.array([0., 1.]), 1.,
                         {}, {}, has_scan_residuals, points)


def test_measure_residual_view_describes_only_the_current_face(add_widget):
    view = ResidualView(MacPreferences())
    add_widget(view)
    histogram = view.plots.histogram
    view.present("First face", _residuals(0.07, 0.04, has_scan_residuals=True))
    assert "±70 µm" in histogram.toolTip() and "mad 59 µm" in histogram.toolTip()

    view.present("Photo-only face", _residuals(0.03, 0, has_scan_residuals=False))
    assert histogram.titleLabel.text == "no points in selection"
    assert not histogram.toolTip()
    assert not _items(histogram)
    assert view.plot.toolTip() == "Photo-only face · distance from the fitted plane"

    view.present("Next face", _residuals(0.12, 0.08, has_scan_residuals=True))
    assert "±120 µm" in histogram.toolTip() and "mad 119 µm" in histogram.toolTip()
    assert "±70 µm" not in histogram.toolTip()
    assert len(_items(histogram)) == 4



def test_clearing_the_measure_view_removes_the_previous_face_title(add_widget):
    view = ResidualView(MacPreferences())
    add_widget(view)
    view.present("First face", _residuals(0.07, 0.04, has_scan_residuals=True))
    assert view.plot.toolTip() == "First face · distance from the fitted plane"

    view.clear()
    histogram = view.plots.histogram
    assert histogram.titleLabel.text == "no data"
    assert not view.plot.toolTip()
    assert not histogram.toolTip()


def test_stacked_residuals_keep_the_current_description_in_the_title(add_widget):
    plots = ResidualPlots(None, None, 0.2, preferences=MacPreferences())
    add_widget(plots.widget)
    plots.draw_histogram(_histogram(), vlim_um=200, mad_um=25, scope="fit")
    assert plots.histogram.titleLabel.text == "fit  ·  ±200 µm  ·  mad 25 µm"
    assert not plots.histogram.toolTip()

    plots.clear_histogram("Counting region points …")
    assert plots.histogram.titleLabel.text == "Counting region points …"
    assert not plots.histogram.toolTip()

    updated = {**_histogram(), "threshold_mm": 0.05, "mad_mm": 0.008}
    plots.draw_histogram(updated, vlim_um=50, mad_um=8, scope="region")
    assert plots.histogram.titleLabel.text == "region  ·  ±50 µm  ·  mad 8 µm"
    assert not plots.histogram.toolTip()
