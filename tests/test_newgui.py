"""The new window, stage 1 (layout design 2026-12-01, R1–R3): the data it changes and its flow. No pixels are tested
(the user looks at the GUI)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.objects.model import load_objects, save_objects
from cloudet.objects.photo import objects_from_photo, step_proposal

from test_objects import _points, _square


# ---------------------------------------------------------------------- the objects: hand changes


def test_a_level_along_a_line_gets_no_angle_and_the_split_is_still_proposed():
    names = [f"ZTXL1{k}" for k in range(1, 7)] + [f"ZTXL2{k}" for k in range(1, 6)]
    P = [(0.0, y, z) for y, z in ((0, 0), (100, 0), (200, 0), (0, 100), (100, 100), (200, 100))]
    P += [(25.0, 50.0 * k, 50.0) for k in range(5)]  # one line, 25 mm off the plane x = 0
    pr = step_proposal("TX_L", names, np.array(P))
    line = next(lv for lv in pr["levels"] if lv["n"] == 5)
    assert line["line"] and line["angle_deg"] is None and line["flatness_mm"] is None
    assert [f"ZTXL2{k}" for k in range(1, 6)] in pr["levels_without_plane"]
    assert pr["parallel"]  # the line's level does not count against it (no angle of its own)


def test_moving_a_sticker_confirming_turning_down_and_undoing_a_split_keep_every_change(tmp_path):
    objs, _ = objects_from_photo(_points())
    save_objects(tmp_path, objs)
    from cloudet.app2.objects_ops import edit_objects

    o = edit_objects(tmp_path, "move photo", "ZBOXL11", "BOX_U", at="t1")
    assert "ZBOXL11" in o.face("BOX_U").photo and "ZBOXL11" not in o.face("BOX_L").photo
    assert o.edits[-1] == {"at": "t1", "op": "move photogrammetry point", "target": "ZBOXL11", "before": "BOX_L",
                           "after": "BOX_U"}
    o = edit_objects(tmp_path, "apply split", "B1_D", at="t2")
    parts = [f.id for f in o.object("B1").faces if f.id.startswith("B1_D")]
    assert len(parts) == 2 and o.proposals[0]["status"] == "applied"
    o = edit_objects(tmp_path, "undo split", "B1_D", at="t3")
    assert [f.id for f in o.object("B1").faces] == ["B1_D"] and len(o.face("B1_D").photo) == 9
    assert o.proposals[0]["status"] == "proposed" and o.edits[-1]["op"] == "undo split"
    o = edit_objects(tmp_path, "reject split", "B1_D", at="t4")
    assert o.proposals[0]["status"] == "rejected" and o.proposal("B1_D") is None
    with pytest.raises(ValueError, match="no split is proposed"):
        edit_objects(tmp_path, "apply split", "B1_D")
    o = edit_objects(tmp_path, "new object", "chamber", "Chamber", at="t5")
    o = edit_objects(tmp_path, "rename face", "BOX_U", "BOX upstream", at="t6")
    again = load_objects(tmp_path)  # every change written and kept
    assert [e["op"] for e in again.edits] == ["move photogrammetry point", "split face", "undo split", "reject split",
                                              "add object", "rename face"]
    assert again.face("BOX_U").name == "BOX upstream" and again.object("chamber").name == "Chamber"


def test_a_split_cannot_be_undone_once_its_parts_were_changed(tmp_path):
    objs, _ = objects_from_photo(_points())
    objs.apply_proposal("B1_D")
    part = next(f for f in objs.object("B1").faces if f.id != "B1_D" and f.id.startswith("B1_D"))
    objs.move_photo(part.photo[0], "BOX_L")
    with pytest.raises(ValueError, match="changed since the split"):
        objs.undo_split("B1_D")


def test_creating_the_objects_writes_them_once_with_the_record(tmp_path):
    from cloudet.app2.objects_ops import create_objects, proposal_rows
    from cloudet.objects.project import project_view

    _photo_project(tmp_path)
    rows = proposal_rows(project_view(tmp_path))
    assert ("Block One › B1_D", "9", rows[[r[0] for r in rows].index("Block One › B1_D")][2]) in rows
    assert "split proposed" in dict((r[0], r[2]) for r in rows)["Block One › B1_D"]
    objs = create_objects(tmp_path, at="t0")
    assert load_objects(tmp_path) is not None and objs.edits[-1]["op"] == "create from photogrammetry names"
    with pytest.raises(ValueError, match="exists"):
        create_objects(tmp_path)


# ---------------------------------------------------------------------- matches: by hand, kept


def _match_result():
    from cloudet.registration.photogrammetry import MatchPair, MatchResult, Similarity

    S = Similarity(np.eye(3), np.zeros(3), 1.0)
    return MatchResult(S, [MatchPair("P1", "S1", (0, 0, 0), 0.1), MatchPair("P2", "S2", (1, 0, 0), 0.2),
                           MatchPair("P3", "S3", (2, 0, 0), 1.6)], 2.0, unmatched_photo=["P4"],
                       unmatched_markers=["S4"])


def test_hand_changes_to_the_matches_need_a_reason_and_keep_one_point_one_sticker():
    from cloudet.objects.matching import change_match

    res = _match_result()
    with pytest.raises(ValueError, match="reason"):
        change_match(res, "exclude", "P3", reason=" ")
    r1 = change_match(res, "exclude", "P3", reason="near the 2 mm limit")
    p3 = next(p for p in r1.pairs if p.photo == "P3")
    assert p3.excluded and p3.note.endswith("exclude: near the 2 mm limit")
    r2 = change_match(r1, "link", "P4", marker="S2", reason="seen in the photos", photo_xyz=(3, 0, 0), distance_mm=0.4)
    assert {(p.photo, p.marker, p.fixed) for p in r2.used_pairs()} == {("P1", "S1", False), ("P4", "S2", True)}
    assert "P2" in r2.unmatched_photo and "P4" not in r2.unmatched_photo and "S4" in r2.unmatched_markers
    with pytest.raises(ValueError, match="excluded pair"):
        change_match(r2, "link", "P2", marker="S3", reason="x")  # S3 is held by P3's exclusion
    with pytest.raises(ValueError, match="exclude it instead"):
        change_match(r2, "unlink", "P1", reason="x")  # an automatic pair would come back
    r3 = change_match(r2, "unlink", "P4", reason="wrong")
    assert all(p.photo != "P4" for p in r3.pairs) and "P4" in r3.unmatched_photo
    r4 = change_match(r1, "include", "P3", reason="checked")
    assert not next(p for p in r4.pairs if p.photo == "P3").excluded


def test_matching_again_keeps_the_pairs_made_by_hand_and_their_notes(tmp_path):
    from cloudet.objects.matching import change_match
    from cloudet.registration.photogrammetry import load_matches, match_auto, save_matches

    rng = np.random.default_rng(3)
    llp = {f"S{k}": rng.uniform(0, 1000, 3) for k in range(12)}
    photo = {f"P{k}": llp[f"S{k}"] + rng.normal(scale=0.05, size=3) for k in range(12)}
    res = match_auto(llp, photo)
    res = change_match(res, "exclude", "P3", reason="mirror face")
    res = change_match(res, "link", "P5", marker="S5", reason="by hand", photo_xyz=photo["P5"], distance_mm=0.1)
    save_matches(tmp_path, res)
    back = load_matches(tmp_path)  # the note is written and read back
    assert next(p for p in back.pairs if p.photo == "P3").note.endswith("exclude: mirror face")
    again = match_auto(llp, photo, previous=back)
    p3 = next(p for p in again.pairs if p.photo == "P3")
    p5 = next(p for p in again.pairs if p.photo == "P5")
    assert p3.excluded and p3.note.endswith("mirror face")
    assert p5.fixed and p5.note.endswith("link: by hand")


# ---------------------------------------------------------------------- overlaps


def _fake_edges(pairs):
    from cloudet.registration.edges import EdgeRecord, EdgeSet

    es = EdgeSet()
    for (a, b), (blocks, inliers) in pairs.items():
        r = SimpleNamespace(n_blocks=blocks, n_inliers=inliers, rmse_mm=0.02, transform=np.eye(4))
        es.records[(a, b)] = EdgeRecord(a, b, "ok", 5000, "", r)
    es.records[("scan_1", "scan_9")] = EdgeRecord("scan_1", "scan_9", "no_overlap", 3)
    return es


def test_overlap_rows_say_what_the_next_adjust_does_and_where_the_adjustment_in_use_differs():
    from cloudet.app2.overlaps import overlap_rows
    from cloudet.project.store import RegistrationParams
    from cloudet.registration.edge_exclusions import EdgeExclusion

    edges = _fake_edges({("scan_8", "scan_11"): (40, 9000), ("scan_13", "scan_12"): (30, 8000),
                         ("scan_5", "scan_13"): (2, 1300)})
    doc = {"edges": [{"source": "scan_8", "target": "scan_11", "used": True, "chi2": 23.0, "dof": 6,
                      "test": {"chi2": 25.3, "dof": 6, "p": 3e-4}},
                     {"source": "scan_13", "target": "scan_12", "used": True, "chi2": 6.0, "dof": 6}]}
    ex = [EdgeExclusion(("scan_12", "scan_13"), "target cell", "2026-11-28")]
    rows = {r.pair: r for r in overlap_rows(edges, RegistrationParams(), ex, doc)}
    assert ("scan_1", "scan_9") not in rows  # no overlap: not a row
    r = rows[("scan_8", "scan_11")]
    assert r.used_next and r.flag() == "⚠ p 0.0003" and r.chi2_dof == pytest.approx(23 / 6) and r.blocks == 40
    r = rows[("scan_13", "scan_12")]
    assert r.excluded and not r.used_next and r.differs and r.flag() == "excluded *"
    assert r.why == "excluded 2026-11-28: target cell"
    r = rows[("scan_5", "scan_13")]
    assert not r.used_next and not r.excluded and r.flag() == "not used" and "blocks" in r.why


def _walls(n_side=150, step=2.0):
    g = np.arange(n_side) * step
    U, V = np.meshgrid(g, g)
    u, v = U.ravel(), V.ravel()
    z = np.zeros_like(u)
    return np.vstack([np.c_[z, u, v], np.c_[u, z, v], np.c_[u, v, z]]) + np.array([1000.0, 0.0, 0.0])


def test_the_review_tells_an_overlap_pulled_apart_by_the_others_from_one_that_does_not_match():
    from cloudet.app2.overlaps import review_overlap_points
    from cloudet.registration.propagate import PoseCovariance

    W = _walls()
    rng = np.random.default_rng(0)
    src = W + rng.normal(scale=0.005, size=W.shape)
    pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {})
    I = np.eye(4)
    pulled = I.copy()
    pulled[0, 3] = 0.3  # the joint solution places the source 0.3 mm off along x
    rv = review_overlap_points("s", "t", src, W, pulled, I, I, pose)
    assert rv.hint_level == "pulled", rv.hint
    meds = sorted(abs(f.median("joint")) for f in rv.faces)
    assert meds[-1] == pytest.approx(300, abs=20) and meds[0] < 20  # the x face shows it, the others not
    assert all(abs(f.median("alone")) < 20 for f in rv.faces if f.alone)
    bad_icp = pulled.copy()  # the ICP itself off as much: both maps large
    rv2 = review_overlap_points("s", "t", src, W, pulled, I, bad_icp, pose)
    assert rv2.hint_level == "overlap", rv2.hint


def test_stripes_along_the_passes_alone_are_not_read_as_a_large_difference():
    """Cubes ±150 µm (the LLP passes' stripes) on a face whose median is small: judged by the faces' medians."""
    from cloudet.app2.overlaps import ReviewFace, judge

    stripes = [((0, 0, 0), +150.0, 100), ((0, 100, 0), -150.0, 100), ((0, 200, 0), +10.0, 1)]
    f = ReviewFace((1.0, 0.0, 0.0), joint=list(stripes), alone=list(stripes))
    assert f.median("joint") == 10.0
    level, hint = judge([f])
    assert level == "ok", hint
    f2 = ReviewFace((1.0, 0.0, 0.0), joint=[((0, y, 0), 300.0, 100) for y in (0, 100, 200)], alone=list(stripes))
    assert judge([f2])[0] == "pulled"
    f3 = ReviewFace((1.0, 0.0, 0.0), joint=[((0, 0, 0), 300.0, 100)], alone=[((0, 0, 0), 0.0, 100)])
    assert judge([f, f3])[0] == "ok"  # one cube alone is shown, not judged


# ---------------------------------------------------------------------- the window

pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _photo_project(root):
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.registration import Scan, ScanSet, save_scans
    from cloudet.registration.markers import MarkerSet, Observation, save_markers
    from cloudet.registration.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry

    (root / "ply").mkdir(parents=True, exist_ok=True)
    W = _walls(40, 5.0)
    for sid in ("scan_1", "scan_2"):
        write_ply_xyz(root / "ply" / f"{sid}.ply", W)
    save_scans(root, ScanSet([Scan("scan_1", "ply/scan_1.ply", fixed=True), Scan("scan_2", "ply/scan_2.ply")]))
    save_markers(root, MarkerSet([Observation("scan_1", "T1", (1.0, 2.0, 3.0)),
                                  Observation("scan_2", "T1", (1.1, 2.0, 3.0))], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint(n, tuple(map(float, x))) for n, x in _points().items()]))
    reg = root / "registration"
    reg.mkdir(exist_ok=True)
    (reg / "transforms.json").write_text(json.dumps({
        "version": 1, "created": "2026-12-01T00:00:00+00:00", "converged": True, "iterations": 5,
        "params": {"variance_components": True}, "used_observations": {"cones": True, "edges": True},
        "reference": {"kind": "scan", "scan": "scan_1"}, "excluded_edges": [],
        "transforms": {"scan_1": np.eye(4).tolist(), "scan_2": np.eye(4).tolist()},
        "classes": {"markers": {"weight_scale": 1.03}, "edges": {"weight_scale": 0.89}},
        "observations": [{"scan": "scan_1", "marker": "T1", "kind": "cone", "residual_mm": [0.01, 0, 0],
                          "sigma_mm": 0.03, "test": {"chi2": 1.0, "dof": 3, "p": 0.8}}],
        "edges": [{"source": "scan_1", "target": "scan_2", "used": True, "chi2": 6.0, "dof": 6,
                   "test": {"chi2": 7.0, "dof": 6, "p": 0.3}}],
    }))
    return root


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from cloudet.app2.window import NewWindow
    from cloudet.registration import edges as edges_mod

    _photo_project(tmp_path)
    monkeypatch.setattr(edges_mod, "load_edges", lambda root, scans=None: _fake_edges({("scan_1", "scan_2"): (20, 9000)}))
    w = NewWindow(tmp_path)
    w.raise_errors = True
    yield w
    w.close()


def _answer(**values):
    """A run_dialog that fills a dialog and accepts it (QInputDialog: text / item)."""
    from PySide6.QtWidgets import QDialog, QInputDialog

    def run(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue(values.get("text", ""))
        elif "fill" in values:
            values["fill"](dlg)
        return QDialog.Accepted
    return run


def test_the_frame_shows_the_run_the_summary_and_the_observations(window):
    w = window
    assert "adjustment of 2026-12-01" in w.run_label.text() and "scan_1 fixed" in w.frame_label.text()
    assert "converged" in w.summary.solution.text() and "overlaps left out: 0" in w.summary.solution.text()
    assert "cones 1.030" in w.summary.weights.text() and "ICP overlaps 0.890" in w.summary.weights.text()
    kinds = [w.table.table.item(i, 0).text() for i in range(w.table.table.rowCount())]
    assert kinds.count("cone") == 2 and kinds.count("ICP overlap") == 1 and kinds.count("photogrammetry") > 10
    w.table.set_kind("ICP overlap")
    assert w.table.table.rowCount() == 1 and w.table.table.item(0, 1).text() == "1 ↔ 2"  # short, whole
    assert w.table.table.item(0, 4).text() == "—"  # an overlap has no prior σ of a point
    assert not w.table.input_buttons["Edit table…"][0].isVisibleTo(w)  # ICP overlaps: no input here
    w.table.set_kind("cone")
    vis = {k: b.isVisibleTo(w) for k, (b, _k) in w.table.input_buttons.items()}
    assert vis == {"Edit table…": True, "Import…": True, "Read file…": False}
    assert w.table.table.item(0, 4).text() == "0.03 (file default)"
    w.table.set_kind("photogrammetry")
    vis = {k: b.isVisibleTo(w) for k, (b, _k) in w.table.input_buttons.items()}
    assert vis == {"Edit table…": True, "Import…": False, "Read file…": True}
    w.table.set_kind("sticker")
    assert not any(b.isVisibleTo(w) for b, _k in w.table.input_buttons.values())  # Mark makes them
    assert "σ obs / √(weight scale)" in w.table.caption.text()
    w.set_workspace("mark")
    assert w.pages.currentWidget() is w.other_page and "current window" in w.other_page.text()
    w.set_workspace("register")
    assert [w.tabs.tabText(i) for i in range(w.tabs.count())] == ["Objects", "Scans", "Runs"]


def test_the_cones_are_the_last_section_of_the_objects_tree(window, qapp):
    w = window
    w.tabs.setCurrentWidget(w.objects_tab.page)
    tab = w.objects_tab
    assert ("cones",) in tab.items and ("cone", "T1") in tab.items
    tab.tree.setCurrentItem(tab.items[("cones",)])
    assert "1 cones · 2 probe values per scan" in w.card.text()
    tab.tree.setCurrentItem(tab.items[("cone_obs", "T1", "scan_2")])
    assert "REFERENCE POINT" in w.card.text() and "0.03 mm (file default)" in w.card.text()
    assert w.view3d.focus is not None and len(w.view3d.focus["points"]) == 2  # both scans' T1, registered
    assert sorted(w.table.selected_keys()) == [("cone", "scan_1", "T1"), ("cone", "scan_2", "T1")]
    opened = []
    w.run_dialog = lambda dlg: opened.append((dlg.tabs.currentIndex(), dlg.cones.table.currentRow())) or 0
    w.card_button["Edit in table…"].click()
    assert opened == [(2, 1)]  # Probe values per scan, the scan_2 row


def _wait(qapp, cond, timeout=30.0):
    import time

    t0 = time.time()
    while not cond():
        qapp.processEvents()
        assert time.time() - t0 < timeout, "timed out"
        time.sleep(0.01)


def test_objects_are_created_from_the_names_and_edited_in_the_tab(window, qapp):
    from cloudet.app2.objects_tab import CreateObjectsDialog

    w = window
    w.tabs.setCurrentWidget(w.objects_tab.page)
    assert w.objects_tab.tree.topLevelItem(0).text(0) == "(no objects yet)"
    seen = []
    w.run_dialog = lambda dlg: (seen.append(dlg.table.rowCount()) or 1) if isinstance(dlg, CreateObjectsDialog) else 0
    w.objects_tab.create()
    assert seen and load_objects(w.project_root) is not None
    _wait(qapp, lambda: w.objects_tab.worker is None and w.objects_tab.items)
    item = w.objects_tab.items[("face", "B1_D")]
    w.objects_tab.tree.setCurrentItem(item)
    assert "split proposed" in w.card.text() and "Split as proposed" in w.card_button
    w.card_button["Split as proposed"].click()
    objs = load_objects(w.project_root)
    assert len([f for f in objs.object("B1").faces if f.id.startswith("B1_D")]) == 2
    w.run_dialog = _answer(text="BOX left")
    w.objects_tab.ask_rename("face", "BOX_L", "BOX_L")
    assert load_objects(w.project_root).face("BOX_L").name == "BOX left"
    w.run_dialog = _answer(text="BOX › BOX_U")
    w.objects_tab.ask_move_photo("ZBOXL12")
    assert "ZBOXL12" in load_objects(w.project_root).face("BOX_U").photo
    w.run_dialog = lambda dlg: 0  # cancelled: nothing
    w.objects_tab.ask_rename("object", "BOX", "BOX")
    assert load_objects(w.project_root).object("BOX").name == "BOX"


def test_overlaps_are_left_out_with_a_reason_and_reviewed(window, qapp, monkeypatch):
    from cloudet.app2 import overlaps as ov
    from cloudet.registration.edge_exclusions import load_edge_exclusions

    w = window
    w.tabs.setCurrentWidget(w.scans_tab.page)
    st = w.scans_tab
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.text(1) == "✓"
    st.tree.setCurrentItem(item)
    assert "OVERLAP 1 ↔ 2" in w.card.text() and "Blocks 20" in w.card.text()
    w.run_dialog = _answer(text="  ")
    with pytest.raises(Exception, match="say why"):
        st.ask_exclude(("scan_1", "scan_2"))
    assert load_edge_exclusions(w.project_root) == []
    w.run_dialog = _answer(text="mirror faces only")
    st.ask_exclude(("scan_1", "scan_2"))
    assert [e.reason for e in load_edge_exclusions(w.project_root)] == ["mirror faces only"]
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.text(1) == "excluded *"  # the adjustment in use still used it
    assert "overlaps left out: 0" in w.summary.solution.text() and "recorded now: 1" in w.summary.solution.text()
    st.include(("scan_1", "scan_2"))
    assert load_edge_exclusions(w.project_root) == [] and st.items[("scan_1", ("scan_1", "scan_2"))].text(1) == "✓"

    W = _walls(100, 3.0)
    pulled = np.eye(4)
    pulled[0, 3] = 0.3
    from cloudet.registration.propagate import PoseCovariance

    rv = ov.review_overlap_points("scan_1", "scan_2", W, W, pulled, np.eye(4), np.eye(4),
                                  PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {}))
    monkeypatch.setattr(ov, "review_overlap", lambda root, a, b: rv)
    st.review(("scan_1", "scan_2"))
    _wait(qapp, lambda: st.review_worker is None)
    assert w.centre.currentWidget() is st.review_widget and len(st.review_widget.plots) == 2 * len(rv.faces)
    assert "other observations pull" in w.card.text()
    w.card_button["Back to 3D"].click()
    assert w.centre.currentWidget() is w.view3d


# ---------------------------------------------------------------------- the review's findings


def test_a_save_of_the_reference_points_never_drops_cones_another_window_saved_meanwhile(tmp_path):
    from cloudet.objects.reference_points import ChangedMeanwhile, load_reference_points, save_reference_points
    from cloudet.registration.markers import MarkerSet, Observation, load_markers, save_markers

    _photo_project(tmp_path)
    st = load_reference_points(tmp_path)  # this window reads
    ms = load_markers(tmp_path)  # the current window's Mark saves a cone T2 meanwhile
    save_markers(tmp_path, MarkerSet(ms.observations + [Observation("scan_1", "T2", (5.0, 5.0, 5.0))],
                                     sigma_mm=ms.sigma_mm))
    with pytest.raises(ChangedMeanwhile):
        save_reference_points(tmp_path, st.references, based_on=st.based_on)
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}  # nothing written
    again = load_reference_points(tmp_path)
    save_reference_points(tmp_path, again.references, based_on=again.based_on)  # read again: saved
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}


def test_the_window_saves_reference_points_only_over_what_it_read(window):
    from cloudet.app2.table_dialog import TableDialog
    from cloudet.registration.markers import MarkerSet, Observation, load_markers, save_markers
    from cloudet.ui.errors import UserError

    w = window
    dlg = TableDialog(w, w.inputs, "cones")
    rows = dlg.cones.rows()
    rows[0]["x"] = "1.5"
    dlg.cones.set_rows(rows)
    ms = load_markers(w.project_root)
    save_markers(w.project_root, MarkerSet(ms.observations + [Observation("scan_2", "T2", (5.0, 5.0, 5.0))],
                                           sigma_mm=ms.sigma_mm))
    with pytest.raises(UserError, match="changed since"):
        dlg.save()
    assert "T2" in {o.marker for o in load_markers(w.project_root).observations}  # the other window's cone kept


def test_the_window_reads_the_project_again_when_a_tab_is_shown_and_before_an_action(window, qapp, monkeypatch):
    from cloudet.project.store import load_settings, save_settings
    from cloudet.registration import edges as edges_mod

    w = window
    w.tabs.setCurrentWidget(w.scans_tab.page)
    assert w.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].text(1) == "✓"
    p = w.project_root / "registration" / "transforms.json"
    doc = json.loads(p.read_text())  # the current window adjusts without the overlap
    doc["edges"][0].update(used=False, reason="excluded: by the other window")
    doc["created"] = "2026-12-02T09:00:00+00:00"
    p.write_text(json.dumps(doc))
    w.tabs.setCurrentWidget(w.objects_tab.page)
    w.tabs.setCurrentWidget(w.scans_tab.page)
    assert w.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].text(1) == "✓ *"
    assert "2026-12-02" in w.run_label.text()
    from dataclasses import replace

    s = load_settings(w.project_root)  # changed in the current window
    save_settings(w.project_root, replace(s, registration=replace(s.registration, voxel_mm=4.0)))
    seen = []
    monkeypatch.setattr(edges_mod, "compute_edges", lambda root, params, **kw: seen.append(params.voxel_mm) or
                        _fake_edges({("scan_1", "scan_2"): (20, 9000)}))
    w.scans_tab.compute()
    _wait(qapp, lambda: w.scans_tab.worker is None)
    assert seen == [4.0]


def test_closing_the_window_waits_for_its_workers(qapp, tmp_path):
    import time

    from cloudet.app2.window import NewWindow
    from cloudet.ui.workers import ComputeWorker

    _photo_project(tmp_path)
    w = NewWindow(tmp_path)
    worker = ComputeWorker(lambda: time.sleep(0.5), w.objects_tab.page)
    worker.start()
    w.close()
    assert worker.isFinished()


def test_every_hand_change_of_the_matches_is_kept_with_its_reason(tmp_path):
    from cloudet.objects.matching import change_match
    from cloudet.registration.photogrammetry import load_matches, match_from_pairs, save_matches

    res = change_match(_match_result(), "exclude", "P3", reason="mirror face")
    res = change_match(res, "include", "P3", reason="checked again")
    res = change_match(res, "link", "P4", marker="S4", reason="seen in the photos")
    res = change_match(res, "unlink", "P4", reason="wrong sticker")
    save_matches(tmp_path, res)
    back = load_matches(tmp_path)
    assert [(e["op"], e["photo"], e["reason"]) for e in back.edits] == [
        ("exclude", "P3", "mirror face"), ("include", "P3", "checked again"), ("link", "P4", "seen in the photos"),
        ("unlink", "P4", "wrong sticker")]
    assert back.edits[1]["before"]["note"].endswith("exclude: mirror face")
    rng = np.random.default_rng(1)
    llp = {f"S{k}": rng.uniform(0, 1000, 3) for k in range(1, 9)}
    photo = {f"P{k}": llp[f"S{k}"] for k in range(1, 9)}
    again = match_from_pairs(llp, photo, [("S1", "P1"), ("S2", "P2"), ("S5", "P5")], previous=back)
    assert again.edits == back.edits  # matching again (pairs given by hand) keeps the history
    p3 = next(p for p in again.pairs if p.photo == "P3")
    assert p3.note.endswith("include: checked again")  # and the note of the same pair


def test_the_review_places_the_source_by_the_target_and_the_icp_transform():
    from cloudet.app2.overlaps import review_overlap_points
    from cloudet.registration.propagate import PoseCovariance
    from cloudet.registration.se3 import make_transform, so3_exp

    W = _walls()
    T_t = make_transform(so3_exp(np.array([0.1, -0.2, 0.3])), np.array([50.0, -20.0, 10.0]))
    T_s = make_transform(so3_exp(np.array([-0.3, 0.1, 0.2])), np.array([-40.0, 30.0, 5.0]))
    tgt = W @ np.linalg.inv(T_t)[:3, :3].T + np.linalg.inv(T_t)[:3, 3]  # each scan in its own exported frame
    src = W @ np.linalg.inv(T_s)[:3, :3].T + np.linalg.inv(T_s)[:3, 3]
    icp = np.linalg.inv(T_t) @ T_s  # source → target's frame
    pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {})
    rv = review_overlap_points("s", "t", src, tgt, T_s, T_t, icp, pose)
    assert rv.alone_summary["n_cells"] > 0 and abs(rv.alone_summary["median_um"]) < 5
    assert rv.hint_level == "ok", rv.hint


def test_parallel_walls_apart_are_two_faces():
    from cloudet.app2.overlaps import group_faces

    def cell(x, med):
        return SimpleNamespace(normal=(1.0, 0.0, 0.0), center=(x, 0.0, 0.0), median_um=med, n_b=100)

    faces = group_faces([cell(0.0, +200.0), cell(5.0, +200.0), cell(500.0, -200.0)], [])
    assert sorted(len(f.joint) for f in faces) == [1, 2]


def test_moving_a_sticker_makes_a_split_proposed_stale_and_undo_keeps_the_parts_as_they_were(tmp_path):
    objs, _ = objects_from_photo(_points())
    objs.move_photo("ZBL1D11", "BOX_U")
    assert objs.proposals[0]["status"].startswith("stale") and objs.proposal("B1_D") is None
    objs2, _ = objects_from_photo(_points())
    new = objs2.apply_proposal("B1_D", names=["lower", "upper"])
    objs2.add_object("other")
    objs2.move_face(new[1].id, "other")
    with pytest.raises(ValueError, match="different objects"):
        objs2.undo_split("B1_D")
    objs2.move_face(new[1].id, "B1")
    objs2.rename_face(new[0].id, "lower plate")
    objs2.undo_split("B1_D")
    before = objs2.edits[-1]["before"]["faces"]
    assert [f["name"] for f in before] == ["lower plate", "upper"] and all(f["photo"] for f in before)
