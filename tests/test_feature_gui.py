"""Circular features (SELECTION card): detect → accept, face side, settings."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QTableWidget

from cloudet.core.plane import Plane
from cloudet.mark.group_model import Group
from support import InMemoryRepository
from cloudet.data.schema import plane_to_json
from cloudet.data.store import CloudetSettings, load_settings, save_settings
from cloudet.ui.app_common import AppCommonMixin
from cloudet.ui.edit_state import EditStateMixin
from cloudet.gui.mark.marker_tools import MarkerTools
from residual_map_testbench import UvPanel
from panel_stubs import GroupsStandIn, ReductionStandIn, RenderStandIn

R = 10.16


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


def _face(features, *, normal_sign=1.0, seed=0):
    """z = 0 face (plus a slight tilt) with raised / sunk discs; returns xyz."""
    rng = np.random.default_rng(seed)
    n = 120 * 120 * 15
    xy = rng.uniform(-60, 60, (n, 2))
    z = 0.0003 * xy[:, 0] + rng.normal(0, 0.015, n)
    keep = np.ones(n, dtype=bool)
    for cx, cy, dh in features:
        inside = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < R
        z[inside] += dh
        keep &= ~inside | (rng.random(n) < 0.3)
    pts = [np.c_[xy[keep], z[keep]]]
    for cx, cy, _dh in features:  # the sticker's edge: a dense ring on the face, as the scanner sees it
        th = rng.uniform(0, 2 * np.pi, 1500)
        ring = np.c_[cx + R * np.cos(th), cy + R * np.sin(th)]
        pts.append(np.c_[ring, 0.0003 * ring[:, 0] + rng.normal(0, 0.015, len(ring))])
    return np.vstack(pts)


class _Harness(QMainWindow, EditStateMixin, AppCommonMixin):
    """The Face dock (u–v map + circular features) on one fitted face."""

    def __init__(self, pts, plane):
        super().__init__()
        self.uv_panel = UvPanel(self)
        self.feature_panel = MarkerTools(self)
        self.render_panel = RenderStandIn(self)
        self.groups_panel = GroupsStandIn(self)
        self.reduction_panel = ReductionStandIn(self)
        self.project_dir = Path("/tmp/cloudet-feature-gui-test")
        self.settings = CloudetSettings()
        self._set_cloud(pts)
        g = Group(id=0, name="G0", indices=np.arange(len(pts)), fit={"planes": [{
            "plane_index": 0,
            **plane_to_json(plane),
            "n_points": len(pts),
            "status": "ok",
            "mad_sigma_mm": 0.015,
            "threshold_mm": 0.5,
        }]})
        self.status_messages: list[str] = []
        self.uv_panel._build_uv_dock()
        self._init_edit_state(InMemoryRepository({("register", "s"): (g,)}))
        self.model.open_scan("s")
        self.model.select(0, "plane", 0)

    def status(self, message):
        self.status_messages.append(str(message))

    def _append_fit_log(self, message):  # no project folder in these tests
        pass

    def guard(self, fn, *, busy=True):
        if self.pumping:  # as the window: an action from inside another's pump is refused
            return False
        return fn()

    def circles(self):
        return self.groups[0]["fit"].get("circles") or []

    def to_uv(self, xyz):
        b = self.aux(self.groups[0]["fit"]["planes"][0])["uv_basis"]
        w = np.asarray(xyz, float) - b["center"]
        return float(w @ b["u"]), float(w @ b["v"])


def _window(qapp, features, normal):
    pts = _face(features)
    w = _Harness(pts, Plane(np.asarray(normal, float), 0.0))
    w.uv_panel.run_pending_uv()  # as the timer the drawing queued does: computes the map, draws it
    return w


def test_detect_review_accept_stores_named_circles(qapp):
    feats = [(-25.0, -20.0, 0.31), (25.0, 18.0, 0.3)]
    w = _window(qapp, feats, [0, 0, 1])
    assert w.feature_panel.feat_detect_btn.isEnabled()
    w.feature_panel._detect_features()
    assert len(w.feature_panel._feat_candidates) == 2
    assert w.feature_panel._feat_review is not None
    w.feature_panel._accept_feature_candidates(list(w.feature_panel._feat_candidates))
    cs = w.circles()
    assert sorted(c["name"] for c in cs) == ["S001", "S002"]
    for c in cs:
        assert c["name_auto"] and "circular_feature" in c["reasons"]
        assert c["normal_offset_mm"] == pytest.approx(0.3, abs=0.03)
        assert c["dot"]["height_mm"] == pytest.approx(0.305, abs=0.01)  # Detect fits get the marker point too (0.31 / 0.3)
        assert c["diameter_mm"] == pytest.approx(20.32) and "rim_detect" in c["reasons"]
        assert min(np.hypot(c["center"][0] - x, c["center"][1] - y) for x, y, _ in feats) < 0.03
    w.feature_panel._detect_features()  # stored ones are skipped
    assert not w.feature_panel._feat_candidates


def test_second_detection_keeps_its_candidates(qapp):
    w = _window(qapp, [(-25.0, -20.0, 0.31), (25.0, 18.0, 0.3)], [0, 0, 1])
    w.feature_panel._detect_features()
    w.feature_panel._accept_feature_candidates(w.feature_panel._feat_candidates[:1])
    w.feature_panel._detect_features()
    assert len(w.feature_panel._feat_candidates) == 1
    w.feature_panel._detect_features()  # review dialog still open from the previous run
    assert len(w.feature_panel._feat_candidates) == 1
    assert w.feature_panel._feat_review is not None and w.feature_panel._feat_review.findChild(QTableWidget).rowCount() == 1


@pytest.mark.parametrize("stale_side", [None, 1])
def test_detect_finds_a_sticker_below_the_normal_every_time(qapp, stale_side):
    """Detection searches both sides of the face on every run; no side is
    stored, and a side saved by older versions (here the wrong one) is ignored."""
    w = _window(qapp, [(10.0, -5.0, -0.31), (-20.0, 15.0, -0.31)], [0, 0, 1])  # face seen from -z
    if stale_side is not None:
        w._set_entity(0, "plane", 0, feature_side=stale_side)
    w.feature_panel._detect_features()
    assert len(w.feature_panel._feat_candidates) == 2
    w.feature_panel._accept_feature_candidates(w.feature_panel._feat_candidates[:1])
    assert w.groups[0]["fit"]["planes"][0].get("feature_side") == stale_side  # not written
    w.feature_panel._detect_features()  # the second run searches both sides again
    assert len(w.feature_panel._feat_candidates) == 1
    w.feature_panel._accept_feature_candidates(list(w.feature_panel._feat_candidates))
    for c in w.circles():
        assert c["normal_offset_mm"] > 0.2
        assert np.dot(c["feature_normal"], [0, 0, -1]) > 0.99
        assert c["reasons"][-2:] == ["circular_feature", "rim_detect"]  # centre: the rim fit from Detect's
    assert sorted(round(c["center"][0]) for c in w.circles()) == [-20, 10]


def _review_button(w, text):
    from PySide6.QtWidgets import QPushButton

    return next(b for b in w.feature_panel._feat_review.findChildren(QPushButton) if b.text() == text)


def test_candidates_are_stored_on_the_face_they_were_found_on(qapp):
    """The review stays open while the user selects another face: Accept
    stores the candidates on the face they were found on."""
    w = _window(qapp, [(-25.0, -20.0, 0.31), (25.0, 18.0, 0.3)], [0, 0, 1])
    w.feature_panel._detect_features()
    p0 = dict(w.groups[0]["fit"]["planes"][0])
    w._append_entity(0, "plane", {**p0, "plane_index": 1})
    w.model.select(0, "plane", 1)
    _review_button(w, "Accept checked").click()
    assert len(w.circles()) == 2
    assert {c["support_plane_index"] for c in w.circles()} == {0}


def test_the_review_closes_with_its_candidates(qapp):
    """Candidates accepted (or cleared) elsewhere: the review showing them
    closes, so its Accept cannot reach candidates that are gone."""
    w = _window(qapp, [(-25.0, -20.0, 0.31), (25.0, 18.0, 0.3)], [0, 0, 1])
    w.feature_panel._detect_features()
    dlg = w.feature_panel._feat_review
    w.feature_panel._accept_feature_candidates(w.feature_panel._feat_candidates[:1])
    assert w.feature_panel._feat_review is None and not dlg.isVisible()
    assert len(w.circles()) == 1


def test_candidates_of_a_face_that_is_gone_are_refused(qapp):
    w = _window(qapp, [(-25.0, -20.0, 0.31)], [0, 0, 1])
    w.feature_panel._detect_features()
    fits = list(w.feature_panel._feat_candidates)
    p0 = dict(w.groups[0]["fit"]["planes"][0])
    w._append_entity(0, "plane", {**p0, "plane_index": 1})
    w._remove_entities(0, "plane", [0])
    with pytest.raises(ValueError, match="detect again"):
        w.feature_panel._accept_feature_candidates(fits)
    assert not w.circles()


def test_accept_without_a_detection_is_refused(qapp):
    w = _window(qapp, [(10.0, -5.0, 0.31)], [0, 0, 1])
    w.feature_panel._detect_features()
    fits = list(w.feature_panel._feat_candidates)
    w.feature_panel._clear_feature_candidates()
    with pytest.raises(ValueError, match="Detect on face first"):
        w.feature_panel._accept_feature_candidates(fits)


def test_there_is_no_click_to_fit(qapp):
    """Markers are fitted on a rim selection or found by Detect; a click on the map does not fit."""
    from PySide6.QtWidgets import QPushButton

    from cloudet.ui.workspace import WORKSPACE_INFO

    w = _window(qapp, [(10.0, -5.0, 0.31)], [0, 0, 1])
    assert not [b for b in w.findChildren(QPushButton) if "click" in b.text().lower() or "flip" in b.text().lower()]
    assert not [a for info in WORKSPACE_INFO.values() for a, _ in info.toolbar if "click" in a]


def test_fit_marker_sits_first_next_to_detect(qapp):
    """Fit marker takes the place Click to fit had: first in the row with Detect on face."""
    w = _window(qapp, [], [0, 0, 1])
    fit, detect = w.uv_panel.uv_fit_circle_btn, w.feature_panel.feat_detect_btn
    row = next(lay for lay in w.findChildren(QHBoxLayout) if lay.indexOf(detect) >= 0)
    assert row.indexOf(fit) == 0 and row.indexOf(detect) == 1


def test_sigma_below_lattice_step_is_an_upper_bound():
    from cloudet.gui.mark.marker_tools import sigma_text

    assert sigma_text(0.0023) == "<10"
    assert sigma_text(0.0214) == "21"
    assert sigma_text(None) == ""


def test_feature_height_spin_goes_to_settings(qapp, tmp_path):
    w = _window(qapp, [], [0, 0, 1])
    w.feature_panel.feat_height_spin.setValue(-0.2)
    assert w.settings.features.height_mm == pytest.approx(-0.2)
    save_settings(tmp_path, w.settings)
    assert load_settings(tmp_path).features.height_mm == pytest.approx(-0.2)
    assert load_settings(tmp_path).features.ring_outer_ratio == pytest.approx(2.1)


def test_residual_map_includes_sticker_tops(qapp):
    """Plane inliers (~tens of µm) must not hide sticker faces on the u–v map."""
    cx, cy, h = -25.0, -20.0, 0.31
    w = _window(qapp, [(cx, cy, h)], [0, 0, 1])
    uv = w.aux(w.groups[0]["fit"]["planes"][0])["uv"]
    assert uv["map_band_mm"] >= h
    # Sticker tops must appear somewhere on the map (not only fit inliers).
    assert float(np.nanmax(np.abs(uv["mean"]))) == pytest.approx(h, abs=0.08)


# --- Fit marker: a rim selection, or a click fitted as Detect on face does ------


def _arm_and_click(w, xyz):
    btn = w.uv_panel.uv_fit_circle_btn
    assert btn.isEnabled()
    btn.click()  # no selection: waits for a click
    assert btn.isChecked()
    u, v = w.to_uv(xyz)
    return w.uv_panel._on_uv_click(u, v)


def _rim_window(qapp, centers, face_lift=0.0, ring_hole=False, print_hole=False):
    """A face with stickers whose rim is dense (as the rim fit sees real stickers).

    ``face_lift``: the face within 2.5 R of each sticker is that much above the
    fitted plane (a face that is not flat). ``ring_hole``: no face points just
    outside the rims (where the face is measured). ``print_hole``: no
    points within 0.72 R (a print that returned nothing).
    """
    rng = np.random.default_rng(3)
    pts = _face([(cx, cy, 0.3) for cx, cy in centers])
    rims = []
    for cx, cy in centers:
        th = rng.uniform(0, 2 * np.pi, 3000)
        rims.append(np.c_[cx + R * np.cos(th), cy + R * np.sin(th), rng.normal(0, 0.015, 3000)])
    pts = np.vstack([pts, *rims])
    for cx, cy in centers:
        pts[np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < 2.5 * R, 2] += face_lift
        if ring_hole:
            r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            pts = pts[(r < 1.05 * R) | (r > 2.3 * R)]
        if print_hole:
            pts = pts[np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) >= 0.72 * R]
    w = _Harness(pts, Plane(np.array([0.0, 0.0, 1.0]), 0.0))
    w.uv_panel.run_pending_uv()
    return w


@pytest.mark.parametrize("off", [(0.0, 0.0), (2.0, 0.0), (5.0, 5.0)])
def test_click_rim_fits_the_sticker(qapp, off):
    """Fit marker by a click: the rim fit from annuli around the click, stored
    as a precise (rim) fit like a selection fit."""
    w = _rim_window(qapp, [(0.0, 0.0)])
    assert _arm_and_click(w, [off[0], off[1], 0.0])
    (c,) = w.circles()
    assert np.hypot(c["center"][0], c["center"][1]) < 0.05
    assert c["reasons"][-2:] == ["circular_feature", "rim_click"]
    assert c["normal_offset_mm"] == pytest.approx(0.3, abs=0.05)
    assert ("⚠" in w.status_messages[-1]) == (np.hypot(*off) > 3.0)  # far clicks are reported
    assert not w.uv_panel.uv_fit_circle_btn.isChecked()  # one click, one fit


def test_rim_fits_measure_the_silver_dot_on_the_local_face(qapp):
    """The face around the sticker is 0.25 mm above the fitted plane: the
    marker point is on the local face plus the dot height, the circle stays
    where it was fitted."""
    from cloudet.mark.stickers import marker_point

    w = _rim_window(qapp, [(0.0, 0.0)], face_lift=0.25)
    assert _arm_and_click(w, [1.0, 0.0, 0.0])
    (c,) = w.circles()
    assert c["center"][2] == pytest.approx(0.0, abs=1e-6)
    assert c["dot"]["face_xyz"][2] == pytest.approx(0.25, abs=0.02)
    assert c["dot"]["height_mm"] == pytest.approx(0.3, abs=0.02) and c["dot"]["n_dot"] > 30
    assert marker_point(c)[2] == pytest.approx(0.55, abs=0.03)
    assert "center_on" not in c and "height_from" not in c
    # its own quality, not placeholders: an independent centre and the scan lines
    chk = c["rim_check"]
    assert chk["detect_offset_mm"] < 0.3 and chk["detect"] is not None and "line_gap_mm" in chk
    q = c["feature_quality"]
    assert q["mismatch"] == chk["detect"]["mismatch"] and q["feature_coverage"] == chk["detect"]["feature_coverage"]


def test_a_rim_fit_without_face_or_dot_points_has_no_marker_point(qapp):
    from cloudet.mark.stickers import marker_point

    w = _rim_window(qapp, [(0.0, 0.0)], ring_hole=True)
    assert _arm_and_click(w, [1.0, 0.0, 0.0])
    (c,) = w.circles()
    assert c["dot"]["face_xyz"] is None and marker_point(c) is None
    w = _rim_window(qapp, [(0.0, 0.0)], print_hole=True)
    assert _arm_and_click(w, [1.0, 0.0, 0.0])
    (c,) = w.circles()
    assert c["dot"]["face_xyz"] is not None and c["dot"]["n_dot"] == 0 and marker_point(c) is None


def test_click_takes_the_sticker_under_it(qapp):
    w = _rim_window(qapp, [(0.0, 0.0), (30.0, 0.0)])
    assert _arm_and_click(w, [28.0, 1.0, 0.0])
    (c,) = w.circles()
    assert np.hypot(c["center"][0] - 30.0, c["center"][1]) < 0.05


def test_click_on_a_rim_fitted_marker_adds_none(qapp):
    w = _rim_window(qapp, [(0.0, 0.0), (30.0, 0.0)])
    assert _arm_and_click(w, [1.0, 0.0, 0.0])
    assert _arm_and_click(w, [-2.0, 1.0, 0.0])
    assert len(w.circles()) == 1 and "is already fitted there" in w.status_messages[-1]  # not even fitted
    assert _arm_and_click(w, [30.5, 0.0, 0.0])  # the other sticker: a second circle
    assert [c["reasons"][-1] for c in w.circles()] == ["rim_click", "rim_click"]


def test_click_fit_reports_a_far_move_and_refuses_a_stored_circle(qapp, monkeypatch):
    """A seed several mm off can end on another circle: say so; never store a second
    circle on a rim-fitted one."""
    import residual_map_testbench as uv_mod
    from cloudet.core.circle import Circle

    w = _rim_window(qapp, [(0.0, 0.0), (30.0, 0.0)])
    real = uv_mod.rim_fit_from_seed
    assert _arm_and_click(w, [0.0, 0.0, 0.0])

    def shifted(pts, plane, diam, seed, **kw):
        res, sel = real(pts, plane, diam, seed, **kw)
        res.circle = Circle(np.asarray(seed) + [5.0, 0.0, 0.0], res.circle.normal, diam, True)
        return res, sel

    monkeypatch.setattr(uv_mod, "rim_fit_from_seed", shifted)
    assert _arm_and_click(w, [24.0, 0.0, 0.0])  # "ends" at x=29, 5 mm from the click
    assert len(w.circles()) == 2 and "5.0 mm from the click" in w.status_messages[-1]
    assert any("5.0 mm from the click" in x for x in w.circles()[1]["feature_quality"]["warnings"])  # kept
    assert _arm_and_click(w, [-21.0, 0.0, 0.0])  # "ends" at x=-16 … not on a stored one: stored
    assert len(w.circles()) == 3
    monkeypatch.setattr(uv_mod, "rim_fit_from_seed",
                        lambda pts, plane, diam, seed, **kw: (lambda r: (setattr(r[0], "circle", Circle(np.array([0.5, 0.0, 0.0]), r[0].circle.normal, diam, True)) or r))(real(pts, plane, diam, seed, **kw)))
    assert _arm_and_click(w, [-30.0, 25.0, 0.0])  # ends on S001 at the origin
    assert len(w.circles()) == 3 and "the fit ended on S001" in w.status_messages[-1]


def test_plain_click_does_nothing_unless_fit_marker_waits(qapp):
    w = _window(qapp, [(0.0, 0.0, 0.3)], [0, 0, 1])
    assert not w.uv_panel._on_uv_click(*w.to_uv([0.0, 0.0, 0.0]))
    assert w.circles() == []


def test_with_a_selection_fit_marker_fits_it_at_once(qapp):
    """A selection takes precedence: the button fits on it and never waits for a click."""
    w = _window(qapp, [(0.0, 0.0, 0.3)], [0, 0, 1])
    btn = w.uv_panel.uv_fit_circle_btn
    btn.click()
    assert btn.isChecked()
    u0, v0 = w.to_uv([-13.0, -13.0, 0.0])
    u1, v1 = w.to_uv([13.0, 13.0, 0.0])
    w.uv_panel._apply_uv_rect(min(u0, u1), max(u0, u1), min(v0, v1), max(v0, v1))
    assert not btn.isChecked()  # a selection cancels the wait
    btn.click()
    assert not btn.isChecked()
    (c,) = w.circles()
    assert "uv_selection" in c["reasons"]


# ---------------------------------------------------------------- one sticker, one circle


def _select_around(w, x, y, half=13.0):
    (u0, v0), (u1, v1) = w.to_uv([x - half, y - half, 0.0]), w.to_uv([x + half, y + half, 0.0])
    w.uv_panel._apply_uv_rect(min(u0, u1), max(u0, u1), min(v0, v1), max(v0, v1))


def test_fit_marker_twice_on_the_same_selection_makes_one_circle(qapp):
    """A successful fit clears the selection: pressing Fit marker again waits
    for a click instead of fitting the same points again."""
    w = _window(qapp, [(-25.0, -20.0, 0.31)], [0, 0, 1])
    _select_around(w, -25.0, -20.0)
    w.uv_panel._on_fit_marker_pressed()
    assert len(w.circles()) == 1 and w.uv_panel._uv_rect is None
    w.uv_panel.uv_fit_circle_btn.click()
    assert len(w.circles()) == 1


def test_a_second_fit_of_the_same_sticker_asks_and_keeps_the_name(qapp):
    """Fitting a sticker that already has a circle (within 1 mm) adds nothing
    without asking; Replace keeps the name the user gave it."""
    w = _window(qapp, [(-25.0, -20.0, 0.31)], [0, 0, 1])
    _select_around(w, -25.0, -20.0)
    w.uv_panel._fit_circle_uv_selection()
    first = w.circles()[0]
    w._set_entity(0, "circle", first["circle_index"], name="M7", name_auto=False)
    asked = []
    w.feature_panel._ask_replace_marker = lambda text: asked.append(text) or False
    _select_around(w, -25.0, -20.0, half=12.0)
    w.uv_panel._fit_circle_uv_selection()
    assert len(asked) == 1 and "M7" in asked[0]
    assert [c["name"] for c in w.circles()] == ["M7"] and w.uv_panel._uv_rect is not None  # kept to retry
    w.feature_panel._ask_replace_marker = lambda text: True
    w.uv_panel._fit_circle_uv_selection()
    (c,) = w.circles()
    assert (c["name"], c["name_auto"]) == ("M7", False)
    # a different selection, the same finish: the same centre (one definition of a rim centre)
    assert np.linalg.norm(np.asarray(c["center"]) - np.asarray(first["center"])) < 0.01


def test_detect_does_not_add_a_circle_where_one_is_already(qapp):
    w = _window(qapp, [(-25.0, -20.0, 0.31), (25.0, 18.0, 0.3)], [0, 0, 1])
    w.feature_panel._detect_features()           # two candidates
    first = w.feature_panel._feat_candidates[0]
    w._append_entity(0, "circle", {               # meanwhile that sticker got a circle (0.3 mm off)
        "center": [float(x) for x in np.asarray(first.circle.center) + [0.3, 0.0, 0.0]],
        "normal": [0, 0, 1], "diameter_mm": 20.32, "diameter_fixed": True, "name": "M3", "name_auto": False,
        "reasons": ["circular_feature", "uv_selection"], "support_plane_index": 0})
    asked = []
    w.feature_panel._ask_replace_marker = lambda text: asked.append(text) or False
    w.feature_panel._accept_feature_candidates(list(w.feature_panel._feat_candidates))
    assert len(asked) == 1 and len(w.circles()) == 1   # cancelled: nothing added ...
    assert len(w.feature_panel._feat_candidates) == 2  # ... and the candidates are still there
    rim_name = w.circles()[0]["name"]
    w.feature_panel._ask_replace_marker = lambda text: True
    w.feature_panel._accept_feature_candidates(list(w.feature_panel._feat_candidates))
    cs = w.circles()
    assert len(cs) == 2 and sum("rim_detect" in c["reasons"] for c in cs) == 2   # the old circle was replaced
    assert rim_name == "M3" and "M3" in {c["name"] for c in cs}               # and its name kept


def test_a_click_on_fit_marker_while_it_fits_is_dropped(qapp, monkeypatch):
    """A click that arrives while the fit runs is not run after it."""
    import types

    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    import residual_map_testbench as uv_mod
    from cloudet.ui.app_common import AppCommonMixin

    w = _window(qapp, [(-25.0, -20.0, 0.31)], [0, 0, 1])
    w.guard = types.MethodType(AppCommonMixin.guard, w)
    btn = w.uv_panel.uv_fit_circle_btn
    real = uv_mod.robust_fit_circle

    def slow_fit(*a, **k):  # the user clicks Fit marker again meanwhile
        assert not btn.isEnabled()  # shown as not pressable while it fits
        pos = QPointF(btn.rect().center())
        for kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
            QApplication.postEvent(btn, QMouseEvent(kind, pos, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        return real(*a, **k)

    monkeypatch.setattr(uv_mod, "robust_fit_circle", slow_fit)
    _select_around(w, -25.0, -20.0)
    btn.click()
    for _ in range(3):
        QApplication.processEvents()
    assert len(w.circles()) == 1
    assert not btn.isChecked()  # the late click did not even arm the click fit
    assert btn.isEnabled()


def test_detect_centres_are_refitted_on_the_rim_and_a_rim_fit_that_wanders_is_not_stored(qapp, monkeypatch):
    """Detect finds the stickers; their centres come from the same rim fit as
    Fit marker, started at Detect's centre. One that moves more than the
    limit (it landed on another edge) is not stored: fit it by hand."""
    from cloudet.mark import sticker_measurements

    w = _window(qapp, [(-25.0, -20.0, 0.31), (25.0, 18.0, 0.3)], [0, 0, 1])
    w.feature_panel._detect_features()
    first, second = w.feature_panel._feat_candidates
    real = sticker_measurements.rim_fit_finish

    def wander(points, plane, diam, seed, **kw):  # the second one lands 3 mm off
        res, sel, rounds = real(points, plane, diam, seed, **kw)
        if np.linalg.norm(np.asarray(seed)[:2] - np.asarray(second.circle.center)[:2]) < 1.0:
            from cloudet.core.circle import Circle

            res.circle = Circle(np.asarray(res.circle.center) + [3.0, 0.0, 0.0], res.circle.normal, diam, True)
        return res, sel, rounds

    monkeypatch.setattr(sticker_measurements, "rim_fit_finish", wander)
    w.feature_panel._accept_feature_candidates([first, second])
    (c,) = w.circles()
    assert c["reasons"][-2:] == ["circular_feature", "rim_detect"]
    moved = np.linalg.norm(np.asarray(c["center"])[:2] - np.asarray(first.circle.center)[:2])
    assert moved < 1.0 and c["dot"]["height_mm"] is not None and c.get("rim_check") is not None
    assert any("by hand" in m and "moved 2.9" in m or "moved 3.0" in m for m in w.status_messages), w.status_messages[-2:]



# ---------------------------------------------------------------- u-v map: drawn from its slot, computed outside notifications


def _count_uv_computations(monkeypatch):
    import residual_map_testbench as uv_mod

    calls = []
    real = uv_mod.plane_uv_data
    monkeypatch.setattr(uv_mod, "plane_uv_data", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    return calls


def test_a_model_notification_draws_the_map_but_never_computes_it(qapp, monkeypatch):
    """Drawing (in model notifications) only schedules a missing map; the deferred run computes it
    once, and later notifications draw it without computing or even slicing the points."""
    w = _Harness(_face([]), Plane(np.array([0.0, 0.0, 1.0]), 0.0))
    calls = _count_uv_computations(monkeypatch)
    w.model.select(0)  # a notification: the map is missing
    w.model.select(0, "plane", 0)
    assert calls == [] and w.uv_panel._uv_scheduled and not w.uv_panel._uv_current
    w.uv_panel.run_pending_uv()  # what the queued timer runs
    assert calls == [1] and w.uv_panel._uv_current
    built = []
    real_computation = w.uv_panel._uv_computation
    monkeypatch.setattr(w.uv_panel, "_uv_computation", lambda *a: (built.append(1), real_computation(*a))[1])
    w.model.select(0)
    w.model.select(0, "plane", 0)  # fresh: drawn from the slot
    assert calls == [1] and built == [] and w.uv_panel._uv_current


def test_a_failed_map_is_reported_once_and_not_computed_again(qapp, monkeypatch):
    import residual_map_testbench as uv_mod

    w = _Harness(_face([]), Plane(np.array([0.0, 0.0, 1.0]), 0.0))
    calls = []

    def broken(*a, **k):
        calls.append(1)
        raise RuntimeError("boom")

    monkeypatch.setattr(uv_mod, "plane_uv_data", broken)
    with pytest.raises(RuntimeError):  # through guard in the window: reported once
        w.uv_panel.run_pending_uv()
    assert "Residual map failed: boom" in w.uv_panel.uv_meta_label.text()
    for _ in range(3):  # later notifications and runs keep the failure for the same inputs
        w.model.select(0)
        w.model.select(0, "plane", 0)
        w.uv_panel.run_pending_uv()
    assert calls == [1]


def test_a_new_display_range_rebuilds_the_histogram_with_it(qapp):
    w = _window(qapp, [], [0, 0, 1])
    p = w.groups[0]["fit"]["planes"][0]
    w.uv_panel.uv_range_spin.setValue(200)
    w.uv_panel._apply_uv_display_settings()
    assert w.aux(p)["residual_hist"]["threshold_mm"] == pytest.approx(0.2)
    assert w.aux(p)["uv"]["vlim_mm"] == pytest.approx(0.2)


def test_map_input_is_refused_while_the_map_is_not_the_active_entitys(qapp):
    """Between a change and its map being computed, clicks and selections on the map drawn before
    would be read in the wrong coordinates: refused."""
    w = _window(qapp, [], [0, 0, 1])
    w.uv_panel.uv_fit_circle_btn.setChecked(True)
    w.uv_panel.uv_bin_mm_spin.setValue(w.uv_panel.uv_bin_mm_spin.value() * 2)  # its key changes
    w.model.select(0)
    w.model.select(0, "plane", 0)  # drawn: missing, scheduled
    assert not w.uv_panel._uv_current
    assert w.uv_panel._on_uv_click(0.0, 0.0) is False
    w.uv_panel._apply_uv_rect(-5.0, 5.0, -5.0, 5.0)
    assert w.uv_panel._uv_rect is None and not w.uv_panel.uv_refit_btn.isEnabled()
    w.uv_panel.run_pending_uv()
    assert w.uv_panel._uv_current


def test_without_a_cloud_the_map_says_so_once_instead_of_retrying(qapp, monkeypatch):
    """Every deferred run leaves a result for its key (here: no cloud), so it is not scheduled again."""
    w = _Harness(_face([]), Plane(np.array([0.0, 0.0, 1.0]), 0.0))
    w._set_cloud(np.empty((0, 3)))
    runs = []
    real = w.uv_panel.run_pending_uv
    monkeypatch.setattr(w.uv_panel, "run_pending_uv", lambda: (runs.append(1), real())[1])
    w.model.select(0)
    w.model.select(0, "plane", 0)
    for _ in range(200):
        qapp.processEvents()
    assert len(runs) <= 1 and not w.uv_panel._uv_scheduled
    assert "Open the scan's cloud" in w.uv_panel.uv_meta_label.text()


def test_the_deferred_map_waits_quietly_while_an_action_pumps(qapp, monkeypatch):
    """Not a user action: no "busy" message, no refusal; it runs once the action is over."""
    w = _Harness(_face([]), Plane(np.array([0.0, 0.0, 1.0]), 0.0))
    calls = _count_uv_computations(monkeypatch)
    w.model.select(0)
    w.model.select(0, "plane", 0)
    w.status_messages.clear()
    w.pumping = 1
    try:
        w.uv_panel._uv_scheduled = False
        w.uv_panel._on_uv_timer()
    finally:
        w.pumping = 0
    assert calls == [] and w.uv_panel._uv_scheduled
    assert not any("busy" in m for m in w.status_messages)
    w.uv_panel._on_uv_timer()
    assert calls == [1] and w.uv_panel._uv_current


def _refit_off_centre(w):
    """A plane refitted on an off-centre, elongated selection: its own axes would differ (centre,
    orientation) from the ones it keeps, those of the face it was selected on."""
    p = w.groups[0]["fit"]["planes"][0]
    b = dict(w.aux(p)["uv_basis"])  # axes no fresh map would choose: rotated 30 deg, centre moved
    c, sn = np.cos(np.radians(30)), np.sin(np.radians(30))
    b["u"], b["v"], b["center"] = c * b["u"] + sn * b["v"], -sn * b["u"] + c * b["v"], b["center"] + 7.0 * b["u"]
    w.aux(p)["uv_basis"] = b
    w.uv_panel._apply_uv_display_settings()  # the face's map in those axes
    basis = {k: np.array(w.aux(p)["uv_basis"][k]) for k in ("u", "v", "center")}
    w.uv_panel._apply_uv_rect(5.0, 25.0, -40.0, 40.0)
    w.uv_panel._refit_uv_selection()
    new = w.groups[0]["fit"]["planes"][-1]
    assert new is not p and "selection_refit" in new["reasons"]
    return new, basis


def _same_axes(w, entry, basis):
    return all(np.allclose(w.aux(entry)["uv_basis"][k], v, atol=1e-3) for k, v in basis.items())


def test_the_maps_axes_outlive_a_failed_map(qapp, monkeypatch):
    """A failure replaces the map, not its u-v axes (a selection rectangle, a refit's kept axes)."""
    import residual_map_testbench as uv_mod

    w = _window(qapp, [], [0, 0, 1])
    new, basis = _refit_off_centre(w)
    real = uv_mod.plane_uv_data
    monkeypatch.setattr(uv_mod, "plane_uv_data", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("gpu")))
    w.uv_panel.uv_bin_mm_spin.setValue(w.uv_panel.uv_bin_mm_spin.value() * 2)
    with pytest.raises(RuntimeError):
        w.uv_panel.run_pending_uv()
    monkeypatch.setattr(uv_mod, "plane_uv_data", real)
    w.uv_panel._apply_uv_display_settings()  # Apply tries the failed map again
    assert w.aux(new).get("uv") is not None and _same_axes(w, new, basis)


@pytest.mark.parametrize("change", ["bin", "range", "band", "backend", "cloud", "group size"])
def test_each_input_of_the_map_makes_it_missing(qapp, change):
    from dataclasses import replace

    w = _window(qapp, [], [0, 0, 1])
    g, p = w.groups[0], w.groups[0]["fit"]["planes"][0]
    up = w.uv_panel
    assert up._uv_state(g, p, "plane") == "fresh"
    if change == "bin":
        up.uv_bin_mm_spin.setValue(up.uv_bin_mm_spin.value() * 2)
    elif change == "range":
        up.uv_range_spin.setValue(300)
    elif change == "band":
        w.settings = replace(w.settings, features=replace(w.settings.features, height_mm=2.0))
    elif change == "backend":
        other = "numpy" if w.settings.detection.compute_backend != "numpy" else "auto"
        w.settings = replace(w.settings, detection=replace(w.settings.detection, compute_backend=other))
    elif change == "cloud":  # the same points, another array: a replaced cloud
        w._set_cloud(np.array(w.full_points, copy=True))
    else:
        g = {**g, "indices": g["indices"][:-1]}
    assert up._uv_state(g, p, "plane") == "missing"


def test_a_refit_selection_keeps_the_axes_it_was_selected_in(qapp):
    w = _window(qapp, [], [0, 0, 1])
    new, basis = _refit_off_centre(w)
    assert _same_axes(w, new, basis)  # the same axes, on the new plane (projected onto it)


def test_a_closed_window_computes_no_map_and_one_run_is_queued_at_a_time(qapp, monkeypatch):
    w = _Harness(_face([]), Plane(np.array([0.0, 0.0, 1.0]), 0.0))
    calls = _count_uv_computations(monkeypatch)
    queued = []
    import residual_map_testbench as uv_mod

    monkeypatch.setattr(uv_mod.QTimer, "singleShot", lambda *a: queued.append(a))
    w.uv_panel._uv_scheduled = False
    for _ in range(3):
        w.model.select(0)
        w.model.select(0, "plane", 0)
    assert len(queued) == 1
    w.closed = True
    w.uv_panel._on_uv_timer()
    assert calls == []
