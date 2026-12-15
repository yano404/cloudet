from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.data.settings import load_settings
from cloudet.register.overlap_faces import FacesFound, OverlapFace
from cloudet.register.overlap_review import OverlapLook
from cloudet.surfaces.face_sampling import OverlapFaceSamples
from tests.support.photo_testbed import qapp
from tests.support.window_actions import wait_for_result
from tests.support.photo_testbed import make_photo_window
from tests.support.register_view_testbed import window


@pytest.mark.rendering
def test_controls_fit_or_scroll(qtbot, window, qapp):
    """Register settings controls fit or scroll at the users window size."""
    from PySide6.QtCore import QPoint, QRect

    window.resize(1240, 700)
    window.show()
    qtbot.waitUntil(lambda: window.windowHandle().isExposed())
    view = window.view3d.size()
    window.register_panes.tabs.setCurrentWidget(window.register_panes.register_settings.page)
    qtbot.waitUntil(window.register_panes.register_settings.page.isVisible)
    settings = window.register_panes.register_settings
    assert window.size().width() == 1240 and window.size().height() == 700
    assert window.view3d.width() >= view.width() and window.view3d.height() >= view.height()
    viewport = settings.scroll.viewport()
    scrollbar = settings.scroll.verticalScrollBar()
    for editor in settings.editors.values():
        scrollbar.setValue(scrollbar.value() + editor.mapTo(viewport, QPoint()).y())
        qtbot.waitUntil(lambda: viewport.rect().contains(QRect(editor.mapTo(viewport, QPoint()), editor.size())))
        assert editor.isVisibleTo(window)
        assert viewport.rect().contains(QRect(editor.mapTo(viewport, QPoint()), editor.size()))
    assert settings.page.rect().contains(
        QRect(settings.apply_btn.mapTo(settings.page, QPoint()), settings.apply_btn.size()))


def test_apply_reports_each_changed_value(monkeypatch, tmp_path):
    """Register apply reports one actual effect per changed value."""
    from dataclasses import replace
    from types import SimpleNamespace

    import cloudet.gui.register.observation_rows as observations
    import cloudet.gui.register.overlap_rows as overlaps
    import cloudet.surfaces.level_proposals as levels
    import cloudet.surfaces.mark_surfaces as project
    from cloudet.data import object_storage
    from cloudet.data import photo_matches
    from cloudet.register import photo_matching as photo
    from cloudet.gui.register.settings import settings_effects
    from cloudet.data.settings import CloudetSettings
    from cloudet.data.scans import ScanSet

    before = CloudetSettings()
    r, v = before.registration, before.rules
    after = replace(before,
        registration=replace(r, photogrammetry_match_mm=2.5, min_blocks=11, min_inliers=4000),
        rules=replace(v, photo_near_mm=1.7, circle_plane_mm=4., circle_plane_deg=11., step_gap_mm=4.,
                      step_plane_mm=2., step_parallel_deg=2., step_line_mm=3., suspect_p=.02, strong_p=.002,
                      same_plane_mm=4., same_plane_deg=11.))
    pairs = [SimpleNamespace(photo="P", marker="S", distance_mm=1.6)]
    monkeypatch.setattr(photo_matches, "load_matches", lambda *_: SimpleNamespace(used_pairs=lambda: pairs))
    monkeypatch.setattr(photo, "match_project", lambda root, params, *, near_mm, save: (
        SimpleNamespace(used_pairs=lambda: [SimpleNamespace(photo="P", marker=str(params.photogrammetry_match_mm))])
        if not save else pytest.fail("a count must not save matches")))
    monkeypatch.setattr(project, "mark_planes", lambda root, *, values: [
        SimpleNamespace(key="face", circle_indices=(values.circle_plane_mm, values.circle_plane_deg))])
    monkeypatch.setattr(object_storage, "load_objects", lambda *_: object())
    monkeypatch.setattr(levels, "level_proposals", lambda objects, photo, rules: {
        "spacing": {"parallel": True, "levels_without_plane": []} if rules.step_gap_mm == 3 else None,
        "thickness": {"parallel": True, "levels_without_plane": []} if rules.step_plane_mm == 1 else None,
        "classified": {"parallel": rules.step_parallel_deg == 1, "levels_without_plane": [rules.step_line_mm]},
    })
    monkeypatch.setattr(overlaps, "overlap_rows", lambda edges, params, *a, **kw: [
        SimpleNamespace(pair="blocks", used_next=params.min_blocks <= 10),
        SimpleNamespace(pair="inliers", used_next=params.min_inliers <= 3000)])
    monkeypatch.setattr(observations, "load_observation_rows", lambda *a, **kw: [
        SimpleNamespace(key="suspect", p=.015, status="use", approximate_check=False),
        SimpleNamespace(key="strong", p=.0015, status="use", approximate_check=False),
        SimpleNamespace(key="approximate", p=.015, status="use", approximate_check=True)])

    lines = settings_effects(tmp_path, ScanSet(), None, before, after).splitlines()
    assert len(lines) == 14
    expected = (
        "on Match to stickers, 1 photogrammetry points pair",
        "1 pairs change their ⚠",
        "1 Mark planes change", "1 Mark planes change",
        "1 faces change whether they can be split", "1 faces change whether they can be split",
        "1 faces change whether their levels are parallel", "1 faces change which levels have no tilt",
        "1 overlaps change", "1 overlaps change",
        "1 observation rows change", "1 observation rows change",
        "the next Review compares planes", "the next Review compares planes",
    )
    assert all(m in line for m, line in zip(expected, lines))
    assert not (tmp_path / "settings.json").exists()


@pytest.mark.rendering
def test_spread_change_refreshes_review(qtbot, window, qapp):
    """Review spread setting updates the current face."""
    view = window.register_panes.face_review
    origin, cell = np.zeros(3), np.array([0])
    horizontal, vertical, normal = np.eye(3)
    face = OverlapFaceSamples("a", origin, origin, normal, horizontal, vertical, 5., 1, 40.25, False,
                cell, cell, np.zeros(1), origin[None], cell)
    found = FacesFound([OverlapFace(tuple(normal), 1, tuple(origin))], 1)
    look = OverlapLook("b", "a", np.eye(4), found)
    view.show_review(look, 0, "joint", face, {}, "Current", face.to_world, transforms={})
    assert "spread 40.25 µm · suspect: over 40 µm" in view.head.toolTip()
    window.register_panes.tabs.setCurrentWidget(window.register_panes.register_settings.page)
    settings = window.register_panes.register_settings
    control = settings.editors["v", "review_suspect_mad_um"]
    assert control.value() == 40
    control.setValue(60)
    assert load_settings(window.project_state.view.root).rules.review_suspect_mad_um == 40
    messages = []
    window.statusBar().messageChanged.connect(messages.append)
    settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not window.job_queue.active, timeout=30_000)
    assert any("new spread threshold" in message for message in messages), messages
    assert load_settings(window.project_state.view.root).rules.review_suspect_mad_um == 60
    assert "suspect" not in view.head.toolTip()
