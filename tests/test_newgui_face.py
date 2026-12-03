"""New Face controls use the legacy map and editing paths."""

from __future__ import annotations

import numpy as np

from test_newgui import _photo_project
from test_newgui_mark_port import mark_window, qapp  # noqa: F401 - fixtures


def fitted_face(host, circles=()):
    plane = {"plane_index": 0, "normal": [1., 0., 0.], "d": -1000., "mad_sigma_mm": 0.01,
             "threshold_mm": 0.5, "status": "ok", "n_points": 1600}
    gid = host.model.add_group(np.arange(1600), fit={"planes": [plane], "circles": list(circles)})
    host.model.select(gid, "plane", 0)
    host.uv_panel.run_pending_uv()
    return gid


def test_display_gear_commits_bin_once_and_matches_legacy_map(mark_window, qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from cloudet.ui.main_window import CloudetAppWindow

    host = mark_window.mark_host
    fitted_face(host)
    face = host.uv_panel
    gear = face.display_settings
    sizes = []
    apply = face._apply_uv_display_settings

    def apply_display():
        sizes.append((face._uv_bin_mm_value(), face.uv_range_spin.value()))
        apply()

    monkeypatch.setattr(face, "_apply_uv_display_settings", apply_display)
    gear.click()
    assert gear.popup.isVisible()
    face.uv_bin_mm_spin.setValue(1.25)
    face.uv_bin_mm_spin.setValue(2.0)
    face.uv_range_spin.setValue(800)
    qapp.processEvents()
    assert sizes == [(0.5, 800)]
    assert tuple(face._uv_img.getLevels()) == (-800, 800)
    QTest.keyClick(face.uv_bin_mm_spin.lineEdit(), Qt.Key_Return)
    qapp.processEvents()
    assert sizes[-1] == (2.0, 800) and len(sizes) == 2
    face.uv_bin_mm_spin.setValue(2.75)
    face.uv_bin_mm_spin.setValue(3.0)
    QTest.mouseClick(gear.popup, Qt.LeftButton, pos=QPoint(-4, -4))
    qapp.processEvents()
    assert not gear.popup.isVisible() and sizes[-1] == (3.0, 800) and len(sizes) == 3
    gear.click()
    gear.click()
    qapp.processEvents()
    assert not gear.popup.isVisible() and len(sizes) == 3

    old = CloudetAppWindow(_photo_project(tmp_path / "old"))
    try:
        fitted_face(old)
        old.uv_panel.uv_bin_mm_spin.setValue(3.0)
        old.uv_panel.uv_range_spin.setValue(800)
        old.uv_panel.uv_apply_display_btn.click()
        new_view, old_view = host._uv_view, old._uv_view
        for key in ("mean", "counts", "u_edges", "v_edges", "vlim_mm", "map_band_mm", "bin_mm"):
            np.testing.assert_array_equal(new_view["uv"][key], old_view["uv"][key])
        for key in ("counts", "edges_mm"):
            np.testing.assert_array_equal(new_view["hist"][key], old_view["hist"][key])
    finally:
        old.model.discard_all()
        old.close()
        qapp.processEvents()
