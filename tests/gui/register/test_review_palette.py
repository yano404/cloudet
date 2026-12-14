"""Check the common mapping from signed distances to colours."""

import numpy as np
import pyqtgraph as pg
import pytest

from cloudet.core.surface_review import ReviewFrame, ReviewGrid, ReviewLabels, ReviewLegend, ReviewSeries, SurfaceReview
from cloudet.gui.common.appearance import DIFFERENCE_COLOURS, difference_colormap
from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.common.residual_plots import ResidualPlots
from cloudet.gui.common.review_data import ReviewData
from cloudet.gui.common.review_plots import ReviewPlots


@pytest.mark.parametrize("name", DIFFERENCE_COLOURS)
def test_zero_separates_blue_from_red(name):
    negative, centre, positive = difference_colormap(name).map(np.array([0.0, 0.5, 1.0]), mode="float")[:, :3]

    assert negative[2] > negative[0]
    assert positive[0] > positive[2]
    assert np.ptp(centre) < 0.03


@pytest.fixture
def displayed_residuals(qtbot):
    preferences = MacPreferences()
    plots = ResidualPlots(None, None, 0.5, preferences=preferences)
    qtbot.addWidget(plots.widget)
    values = np.array([[-0.1, 0.1]])
    plots.draw_map({"mean": values, "u_edges": [0, 1], "v_edges": [0, 1, 2], "vlim_mm": 0.5},
                   "Face", keep_zoom=True)
    plots.draw_histogram({"counts": [1, 1], "n_used": 2, "edges_mm": [-0.2, 0, 0.2]},
                         vlim_um=500, mad_um=0, scope="fit")
    return preferences, plots


def test_residuals_recolour_in_place(displayed_residuals):
    preferences, plots = displayed_residuals
    image, = [item for item in plots.map.items if isinstance(item, pg.ImageItem)]
    before = image.image

    preferences.update(difference_colours="RdBu")

    assert image.image is before
    np.testing.assert_array_equal(image.lut, difference_colormap("RdBu").getLookupTable(nPts=256))


@pytest.fixture
def displayed_comparison(qtbot):
    preferences = MacPreferences()
    origin, horizontal, vertical = np.zeros(3), np.eye(3)[0], np.eye(3)[1]
    frame = ReviewFrame(origin, horizontal, vertical, origin,
                        lambda x, y: origin + horizontal * x + vertical * y)
    series = ReviewSeries("source", np.array([[0., 0., 0.1]]), np.array([True]),
                          np.array([0.1]), np.array([-0.1]))
    reference = ReviewSeries("reference", np.array([[0., 0., 0.2]]), np.array([True]),
                             np.array([0.2]), np.array([0.1]))
    surface = SurfaceReview(frame, ReviewGrid(1., np.array([0]), np.array([0])), (series, reference),
                            ReviewLegend("Face", "", ()), ReviewLabels("fit"))
    data = ReviewData(map_mode="gaps")
    data.show(surface)
    plots = ReviewPlots(data, lambda _: "#888888", lambda *_: None, lambda *_: None)
    plots.follow_difference_colours(preferences)
    qtbot.addWidget(plots.widget)
    return preferences, data, plots


@pytest.mark.parametrize("focus, expected", [("source", "RdBu"), (None, "viridis")])
def test_only_signed_differences_change(displayed_comparison, focus, expected):
    preferences, data, plots = displayed_comparison
    data.focus = focus
    plots.draw_map()
    image, = [item for item in plots.proj_plot.items() if isinstance(item, pg.ImageItem) and item.image.ndim == 2]
    before = image.image

    preferences.update(difference_colours="RdBu")

    assert image.image is before
    assert image.getColorMap().name == expected
