"""The new window, stage 1 (layout design 2026-12-01, R1–R3): the data it changes and its flow. No pixels are tested
(the user looks at the GUI)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from cloudet.data.objects import load_objects, save_objects
from cloudet.register.plane_levels import propose_levels

from test_objects import _points, _sample_objects, _square
from support import read_project_json
from window_actions import wait_for_result


# ---------------------------------------------------------------------- the objects: hand changes


def test_a_level_along_a_line_gets_no_angle_and_the_split_is_still_proposed():
    names = [f"ZTXL1{k}" for k in range(1, 7)] + [f"ZTXL2{k}" for k in range(1, 6)]
    P = [(0.0, y, z) for y, z in ((0, 0), (100, 0), (200, 0), (0, 100), (100, 100), (200, 100))]
    P += [(25.0, 50.0 * k, 50.0) for k in range(5)]  # one line, 25 mm off the plane x = 0
    pr = propose_levels("TX_L", names, np.array(P))
    line = next(lv for lv in pr["levels"] if lv["n"] == 5)
    assert line["line"] and line["angle_deg"] is None and line["flatness_mm"] is None
    assert [f"ZTXL2{k}" for k in range(1, 6)] in pr["levels_without_plane"]
    assert pr["parallel"]  # the line's level does not count against it (no angle of its own)


def test_moving_a_sticker_confirming_turning_down_and_undoing_a_split_keep_every_change(tmp_path):
    objs = _sample_objects(_points())
    save_objects(tmp_path, objs)
    from cloudet.register.object_edits import edit_objects

    o = edit_objects(tmp_path, "move photo", "ZBOXL11", "BOX_U", at="t1")
    assert "ZBOXL11" in o.face("BOX_U").photo and "ZBOXL11" not in o.face("BOX_L").photo
    assert o.edits[-1] == {"at": "t1", "op": "move photogrammetry point", "target": "ZBOXL11", "before": "BOX_L",
                           "after": "BOX_U"}
    o = edit_objects(tmp_path, "apply split", "B1_D", at="t2")
    parts = [f.id for f in o.object("B1").faces if f.made.get("of") == "B1_D"]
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
    objs = _sample_objects(_points())
    part, _ = objs.apply_proposal("B1_D")
    objs.move_photo(part.photo[0], "BOX_L")
    with pytest.raises(ValueError, match="changed since the split"):
        objs.undo_split("B1_D")


# ---------------------------------------------------------------------- matches: by hand, kept


def _match_result():
    from cloudet.data.photogrammetry import MatchPair, MatchResult, Similarity

    S = Similarity(np.eye(3), np.zeros(3), 1.0)
    return MatchResult(S, [MatchPair("P1", "S1", (0, 0, 0), 0.1), MatchPair("P2", "S2", (1, 0, 0), 0.2),
                           MatchPair("P3", "S3", (2, 0, 0), 1.6)], 2.0, unmatched_photo=["P4"],
                       unmatched_markers=["S4"])


def test_hand_changes_to_the_matches_need_a_reason_and_keep_one_point_one_sticker():
    from cloudet.register.matching import change_match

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
    from cloudet.register.matching import change_match
    from cloudet.data.photogrammetry import load_matches, save_matches
    from cloudet.register.photo_matching import match_auto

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
    from cloudet.register.overlaps import EdgeRecord, EdgeSet
    from cloudet.register.icp import IcpResult

    es = EdgeSet()
    for (a, b), (blocks, inliers) in pairs.items():
        r = IcpResult(transform=np.eye(4), information=np.eye(6) * 1e4, information_origin=(0.0, 0.0, 0.0),
                      n_correspondences=inliers + 500, n_inliers=inliers, n_information=inliers, rmse_mm=0.02,
                      sigma_mm=0.02, fitness=0.9, n_blocks=blocks, shape_information=np.eye(6))  # a Pre-check reads it
        es.records[(a, b)] = EdgeRecord(a, b, "ok", 5000, "", r)
    es.records[("scan_1", "scan_9")] = EdgeRecord("scan_1", "scan_9", "no_overlap", 3)
    return es


def test_overlap_rows_say_what_the_next_adjust_does_and_where_the_adjustment_in_use_differs():
    from cloudet.gui.register.overlap_rows import overlap_rows
    from cloudet.data.store import RegistrationParams
    from cloudet.data.overlap_exclusions import EdgeExclusion

    edges = _fake_edges({("scan_8", "scan_11"): (40, 9000), ("scan_13", "scan_12"): (30, 8000),
                         ("scan_5", "scan_13"): (2, 1300)})
    doc = {"edges": [{"source": "scan_8", "target": "scan_11", "used": True, "chi2": 23.0, "dof": 6,
                      "test": {"chi2": 25.3, "dof": 6, "p": 3e-4}},
                     {"source": "scan_13", "target": "scan_12", "used": True, "chi2": 6.0, "dof": 6}]}
    ex = [EdgeExclusion(("scan_12", "scan_13"), "target cell", "2026-11-28")]
    rows = {r.pair: r for r in overlap_rows(edges, RegistrationParams(), ex, doc)}
    assert ("scan_1", "scan_9") not in rows  # no overlap: not a row
    r = rows[("scan_8", "scan_11")]
    assert r.used_next and r.flag() == "✓ · 0.0003" and r.chi2_dof == pytest.approx(23 / 6) and r.blocks == 40
    r = rows[("scan_13", "scan_12")]
    assert r.excluded and not r.used_next and r.differs and r.flag() == "✗ left out"
    assert r.why == "excluded 2026-11-28: target cell"
    r = rows[("scan_5", "scan_13")]
    assert not r.used_next and not r.excluded and r.flag() == "rule: " + r.why and "blocks" in r.why


def _walls(n_side=150, step=2.0):
    g = np.arange(n_side) * step
    U, V = np.meshgrid(g, g)
    u, v = U.ravel(), V.ravel()
    z = np.zeros_like(u)
    return np.vstack([np.c_[z, u, v], np.c_[u, z, v], np.c_[u, v, z]]) + np.array([1000.0, 0.0, 0.0])


# ---------------------------------------------------------------------- the window

pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _photo_project(root):
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.scans import Scan, ScanSet, save_scans
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry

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
    from cloudet.gui.window import NewWindow
    from cloudet.register import overlaps as edges_mod

    _photo_project(tmp_path)
    cached_edges = _fake_edges({("scan_1", "scan_2"): (20, 9000)})
    monkeypatch.setattr(edges_mod, "load_edges", lambda _root, _scans=None, **_selection: cached_edges)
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


@pytest.mark.rendering
def test_the_frame_shows_the_run_the_summary_and_the_observations(window):
    w = window
    assert "adjustment of 2026-12-01" in w.run_label.text() and "scan_1 fixed" in w.run_label.toolTip() and w.frame_label.isHidden()
    assert w.register_panes.summary.convergence.isHidden() and "uses:" not in w.register_panes.summary.solution.toolTip()
    assert w.register_panes.summary.solution.text().startswith("Solution shown:")
    assert len(w.register_panes.summary.solution.text().split("<br>")) <= 4  # a card: about 4 lines
    fit = w.register_panes.summary.cards["overall_fit"]
    assert "OVERALL FIT" in fit.text()
    assert "cones 1.030" in fit.toolTip() and "ICP overlaps 0.890" in fit.toolTip()
    kinds = [w.register_panes.table.table.item(i, 1).text() for i in range(w.register_panes.table.table.rowCount())]
    assert kinds.count("cone") == 2 and kinds.count("ICP overlap") == 1 and kinds.count("photogrammetry") > 10
    w.register_panes.table.set_kind("ICP overlap")
    assert w.register_panes.table.table.rowCount() == 1 and w.register_panes.table.table.item(0, 2).text() == "1 ↔ 2"  # short, whole
    assert w.register_panes.table.table.item(0, 5).text() == "—"  # an overlap has no prior σ of a point
    assert not w.register_panes.table.input_buttons["Edit table…"][0].isVisibleTo(w)  # ICP overlaps: no input here
    w.register_panes.table.set_kind("cone")
    vis = {k: b.isVisibleTo(w) for k, (b, _k) in w.register_panes.table.input_buttons.items()}
    assert vis == {"Edit table…": True, "Import…": True, "Read file…": False}
    assert w.register_panes.table.table.item(0, 5).text() == "0.03 (file default)"
    w.register_panes.table.set_kind("photogrammetry")
    vis = {k: b.isVisibleTo(w) for k, (b, _k) in w.register_panes.table.input_buttons.items()}
    assert vis == {"Edit table…": True, "Import…": False, "Read file…": True}
    w.register_panes.table.set_kind("sticker")
    assert not any(b.isVisibleTo(w) for b, _k in w.register_panes.table.input_buttons.values())  # Mark makes them
    assert "σ obs / √(weight scale)" in w.register_panes.table.table.horizontalHeader().toolTip()
    w.set_workspace("mark")
    assert w.pages.currentWidget() is w.view3d
    assert w.mark_page.isVisibleTo(w)
    assert all(not w.dockset.docks[name].isVisibleTo(w) for name in w.dockset.names_of("register"))
    w.set_workspace("register")
    assert w.pages.currentWidget() is w.view3d and w.dockset.docks["observations"].isVisibleTo(w)
    assert [w.register_panes.tabs.tabText(i) for i in range(w.register_panes.tabs.count())] == ["Objects", "Positions", "Solutions", "Settings"]


@pytest.mark.rendering
def test_the_cones_are_the_last_section_of_the_objects_tree(qtbot, window, qapp):
    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    tab = w.register_panes.objects_tab
    wait_for_result(qtbot, lambda: ("cones",) in tab.items and ("cone", "T1") in tab.items, timeout=30_000)
    tab.tree.setCurrentItem(tab.items[("cones",)])
    assert "1 cones · 2 probe values" in w.register_panes.card.text()
    tab.tree.setCurrentItem(tab.items[("cone_obs", "T1", "scan_2")])
    assert "REFERENCE POINT" in w.register_panes.card.text() and "0.03 mm (file default)" in w.register_panes.card.text()
    assert w.placed_view.content is not None and len(w.placed_view.content.points) == 2  # both scans' T1, registered
    assert sorted(w.register_panes.table.selected_keys()) == [("cone", "scan_1", "T1"), ("cone", "scan_2", "T1")]
    opened = []
    w.run_dialog = lambda dlg: opened.append((dlg.tabs.currentIndex(), dlg.cones.table.currentRow())) or 0
    w.register_panes.card_button["Edit in table…"].click()
    assert opened == [(2, 1)]  # Probe values per scan, the scan_2 row


@pytest.mark.rendering
def test_objects_are_created_from_the_names_and_edited_in_the_tab(qtbot, window, qapp):
    from PySide6.QtWidgets import QInputDialog

    from cloudet.gui.register.name_rules_dialog import NameRulesDialog
    from cloudet.data.store import load_settings

    w = window
    tab = w.register_panes.objects_tab
    w.register_panes.tabs.setCurrentWidget(tab.page)
    assert load_objects(w.project_state.view.root) is None
    assert not tab.create_btn.isEnabled()
    assert "Name rules" in tab.create_btn.toolTip() and not tab.set_rules_btn.isHidden()
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("photo", "ZBOXL12", None) in tab.items, timeout=30_000)
    w.run_dialog = _answer(text="Rail")
    tab.new_object()
    assert load_objects(w.project_state.view.root).object("Rail").name == "Rail"

    def answer_face(dlg):
        assert isinstance(dlg, QInputDialog)
        dlg.setTextValue("Rail (Rail)" if dlg.comboBoxItems() else "Rail bracket")
        return 1

    w.name_rules.edit()
    dlg = w.name_rules.dialog
    assert isinstance(dlg, NameRulesDialog) and not dlg.isModal()
    w.name_rules.edit()
    assert w.name_rules.dialog is dlg
    w.run_dialog = answer_face
    tab.new_face()
    assert any(item.text(0) == "Rail" and item.child(0).text(0) == "Rail bracket"
               for item in dlg._object_items())
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("face", "Rail_bracket") in tab.items, timeout=30_000)
    photos = ("ZBOXL12", "ZBOXL13")
    for name in photos:
        tab.items[("photo", name, None)].setSelected(True)
    w.run_dialog = _answer(fill=lambda dlg: dlg.faces.setCurrentIndex(dlg.faces.findData("Rail_bracket")))
    tab.move_selected_photo()
    assert load_objects(w.project_state.view.root).face("Rail_bracket").photo == photos

    shown = {dlg.preview_table.item(i, 0).text(): dlg.preview_table.item(i, 1).text()
             for i in range(dlg.preview_table.rowCount())}
    assert all(shown[name] == "Rail › Rail bracket" for name in photos)
    from support import instrument_name_rules

    dlg.example_button.click()
    assert dlg.tree.topLevelItem(0).text(0) == "Frame"
    dlg.fill(instrument_name_rules())
    dlg.apply_button.click()
    assert w.name_rules.dialog is None
    assert any(o.name == "FRAME" and "SQ" in o.symbols for o in load_settings(w.project_state.view.root).name_rules.objects)
    assert tab.create_btn.isEnabled()
    assert load_objects(w.project_state.view.root).face("Rail_bracket").photo == photos
    wait_for_result(qtbot, lambda: tab.reads.worker is None and ("face", "B1_D") in tab.items, timeout=30_000)
    objs = load_objects(w.project_state.view.root)
    assert {f.name for f in objs.object("B1").faces} == {"downstream", "downstream flange"}
    assert objs.face_of_photo("ZBL1D21").name == "downstream flange"
    assert objs.face_of_photo("ZBL1D23").name == "downstream"
    w.run_dialog = _answer(text="BOX inside")
    tab.ask_rename("face", "BOX_L", "left")
    assert load_objects(w.project_state.view.root).face("BOX_L").name == "BOX inside"
    w.run_dialog = _answer(fill=lambda dlg: dlg.faces.setCurrentIndex(dlg.faces.findData("BOX_U")))
    tab.ask_move_photo("ZBOXL11")
    assert "ZBOXL11" in load_objects(w.project_state.view.root).face("BOX_U").photo


@pytest.mark.rendering
def test_mark_faces_are_selected_by_hand_and_reload(window, monkeypatch):
    from cloudet.register.object_edits import edit_objects
    from cloudet.register import object_inputs_view as project_module
    from cloudet.register.assign import MarkFace, assign_mark_faces
    from cloudet.data.objects import Objects

    root = window.project_state.view.root
    edit_objects(root, "new object", "rail", "Rail")
    edit_objects(root, "new face", "rail", "Rail bracket")
    edit_objects(root, "move photo", ("ZBOXL12",), "Rail_bracket")
    marks = [MarkFace("scan_1", 4, 0, "side", 1, ("S12",), ("ZBOXL12",)),
             MarkFace("scan_2", 3, 1, "corner", 1, ("S12",), ("ZBOXL12",))]
    monkeypatch.setattr(project_module, "mark_faces", lambda _, **kwargs: marks)
    assert assign_mark_faces(load_objects(root), marks).given == {}

    def choose(dlg):
        assert dlg.table.item(0, 1).text() == "S12"
        assert all(combo.currentText() == "—" for combo in dlg.choices.values())
        dlg.choices[marks[0].key].setCurrentIndex(1)
        return 1

    window.run_dialog = choose
    window.register_panes.objects_tab.mark_faces()
    saved = load_objects(root) or Objects()
    assert assign_mark_faces(saved, marks).given == {marks[0].key: "Rail_bracket"}
    view = project_module.project_view(root)
    assert [source.mark_key for source in view.mark_sources["Rail_bracket"]] == [marks[0].key]

    def clear(dlg):
        assert dlg.choices[marks[0].key].currentData() == "Rail_bracket"
        assert dlg.choices[marks[1].key].currentText() == "—"
        dlg.choices[marks[0].key].setCurrentIndex(0)
        return 1

    window.run_dialog = clear
    window.register_panes.objects_tab.mark_faces()
    assert assign_mark_faces(load_objects(root), marks).given == {}


@pytest.mark.rendering
def test_overlaps_are_left_out_with_a_reason(window, qapp, monkeypatch):
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.text(1) == "✓ · 0.3"
    st.tree.setCurrentItem(item)
    assert "OVERLAP 1 ↔ 2" in w.register_panes.card.text() and "20 blocks" in w.register_panes.card.toolTip()  # the ICP's settings: on hovering
    assert len(w.register_panes.card.text().split("<br>")) == 3  # OVERLAP · ICP · test
    assert "χ²/dof" in w.register_panes.card.text() and ", p " in w.register_panes.card.text()
    assert w.register_panes.card_check is not None and w.register_panes.card_check.isChecked()  # the card's use: the table's check box
    st.exclude(("scan_1", "scan_2"), "mirror faces only")
    assert [e.reason for e in load_edge_exclusions(w.project_state.view.root)] == ["mirror faces only"]
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.text(1) == "✗ left out"  # the use and the p only: no "*"
    st.tree.setCurrentItem(item)
    assert "left out · the solution used it" in w.register_panes.card.text()  # in words
    assert "Adjust now: left out (use unticked" in w.register_panes.card.toolTip()
    assert "left out" not in w.register_panes.summary.solution.toolTip()
    st.include(("scan_1", "scan_2"))
    assert load_edge_exclusions(w.project_state.view.root) == [] and st.items[("scan_1", ("scan_1", "scan_2"))].text(1) == "✓ · 0.3"



def test_a_save_of_the_reference_points_never_drops_cones_another_window_saved_meanwhile(tmp_path):
    from cloudet.data.markers import ChangedMeanwhile
    from cloudet.register.reference_points import load_reference_points, save_reference_points
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    _photo_project(tmp_path)
    st = load_reference_points(tmp_path)  # this window reads
    ms = load_markers(tmp_path)  # the old window's Mark saves a cone T2 meanwhile
    save_markers(tmp_path, MarkerSet(ms.observations + [Observation("scan_1", "T2", (5.0, 5.0, 5.0))],
                                     sigma_mm=ms.sigma_mm))
    with pytest.raises(ChangedMeanwhile):
        save_reference_points(tmp_path, st.references, based_on=st.based_on)
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}  # nothing written
    again = load_reference_points(tmp_path)
    save_reference_points(tmp_path, again.references, based_on=again.based_on)  # read again: saved
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}


@pytest.mark.rendering
def test_the_window_saves_reference_points_only_over_what_it_read(window):
    from cloudet.gui.register.table_dialog import TableDialog
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
    from cloudet.gui.common.errors import UserError

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "cones")
    rows = dlg.cones.rows()
    rows[0]["x"] = "1.5"
    dlg.cones.set_rows(rows)
    ms = load_markers(w.project_state.view.root)
    save_markers(w.project_state.view.root, MarkerSet(ms.observations + [Observation("scan_2", "T2", (5.0, 5.0, 5.0))],
                                           sigma_mm=ms.sigma_mm))
    with pytest.raises(UserError, match="changed since"):
        dlg.save()
    assert "T2" in {o.marker for o in load_markers(w.project_state.view.root).observations}  # the other window's cone kept


@pytest.mark.rendering
def test_the_window_reads_the_project_again_when_a_tab_is_shown_and_before_an_action(qtbot, window, qapp, monkeypatch):
    from cloudet.data.store import load_settings, save_settings
    from cloudet.register import overlaps as edges_mod

    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    assert w.register_panes.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].text(1).startswith("✓")
    p = w.project_state.view.root / "registration" / "transforms.json"
    doc = read_project_json(p)  # the old window adjusts without the overlap
    doc["edges"][0].update(used=False, reason="excluded: by the other window")
    doc["created"] = "2026-12-02T09:00:00+00:00"
    p.write_text(json.dumps(doc))
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    assert w.register_panes.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].text(1) == "✓"  # use and p only
    assert "1 treated otherwise by the solution shown" in w.register_panes.scans_tab.summary.text()  # read again: said in words
    assert "2026-12-02" in w.run_label.text()
    from dataclasses import replace

    s = load_settings(w.project_state.view.root)  # changed in the old window
    save_settings(w.project_state.view.root, replace(s, registration=replace(s.registration, voxel_mm=4.0)))
    seen = []
    monkeypatch.setattr(edges_mod, "compute_edges", lambda root, params, **kw: seen.append(params.voxel_mm) or
                        _fake_edges({("scan_1", "scan_2"): (20, 9000)}))
    w.register_panes.scans_tab.compute()
    wait_for_result(qtbot, lambda: w.register_panes.scans_tab.worker is None, timeout=30_000)
    assert seen == [4.0]


@pytest.mark.rendering
def test_closing_the_window_waits_for_its_workers(qapp, tmp_path, qtbot):
    from threading import Event

    from cloudet.gui.window import NewWindow
    from cloudet.gui.common.workers import ComputeWorker

    _photo_project(tmp_path)
    w = NewWindow(tmp_path)
    reading, stopped = Event(), Event()

    def work_until_stopped():
        reading.set()
        assert stopped.wait(15), "the window did not stop its worker"

    worker = ComputeWorker(work_until_stopped, w.register_panes.objects_tab.page)
    worker.stop = stopped.set
    worker.start()
    try:
        qtbot.waitUntil(reading.is_set)
        assert w.close()
        assert stopped.is_set()
        assert worker.isFinished()
        assert worker.error is None
    finally:
        stopped.set()


def test_every_hand_change_of_the_matches_is_kept_with_its_reason(tmp_path):
    from cloudet.register.matching import change_match
    from cloudet.data.photogrammetry import load_matches, save_matches
    from cloudet.register.photo_matching import match_from_pairs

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


def test_moving_a_sticker_makes_a_split_proposed_stale_and_undo_keeps_the_parts_as_they_were(tmp_path):
    objs = _sample_objects(_points())
    objs.move_photo("ZBL1D11", "BOX_U")
    assert objs.proposals[0]["status"].startswith("stale") and objs.proposal("B1_D") is None
    objs2 = _sample_objects(_points())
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



@pytest.mark.rendering
def test_the_panes_are_docks_closed_and_opened_again_and_the_layout_reset(qtbot, window, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    size = (w.width(), w.height())
    ds = w.dockset
    assert set(ds.docks) == {"browser", "observations", "review", "precheck", "compare", "registration"}
    for name, d in ds.docks.items():
        assert d.windowTitle()
        assert bool(d.features() & QDockWidget.DockWidgetClosable) == (name != "review")
        assert d.features() & QDockWidget.DockWidgetFloatable
    assert "QMainWindow::separator { width: 7px" in w.styleSheet() and "separator:hover" in w.styleSheet()
    acts = {a.text(): a for a in w.view_menu.actions()}
    assert {"Review", "Pre-check", "Compare", "Observations", "Registration", "Reset layout"} <= set(acts)
    acts["Review"].trigger()
    qtbot.waitUntil(lambda: ds.docks["review"].isVisibleTo(w))
    assert not ds.docks["review"].close()
    acts["Review"].trigger()  # this action always brings Review forward
    qtbot.waitUntil(lambda: ds.docks["review"].isVisibleTo(w))
    assert ds.docks["review"].isVisibleTo(w)
    ds.docks["compare"].close()
    acts["Compare"].trigger()
    qtbot.waitUntil(lambda: ds.docks["compare"].isVisibleTo(w))
    assert ds.docks["compare"].isVisibleTo(w)
    w.removeDockWidget(ds.docks["registration"])  # moved away, then Reset layout: as the layout design has it
    w.addDockWidget(Qt.LeftDockWidgetArea, ds.docks["registration"])
    ds.docks["registration"].show()
    acts["Reset layout"].trigger()
    qtbot.waitUntil(lambda: w.dockWidgetArea(ds.docks["registration"]) == Qt.RightDockWidgetArea)
    assert w.dockWidgetArea(ds.docks["registration"]) == Qt.RightDockWidgetArea
    assert w.dockWidgetArea(ds.docks["browser"]) == Qt.LeftDockWidgetArea and w.centralWidget() is w.pages
    assert abs(ds.docks["browser"].width() - 320) <= 20 and abs(ds.docks["registration"].width() - 280) <= 20
    tabbed = {d.objectName() for d in w.tabifiedDockWidgets(ds.docks["observations"])}
    assert tabbed == {"n2_dock_review", "n2_dock_precheck", "n2_dock_compare"}  # tabbed, never stacked
    for ws in ("measure", "register", "mark", "register"):  # 1240×700 kept whatever is shown
        if ws != "register":
            w.status("Photogrammetry: Register status")
        w.set_workspace(ws)
        qtbot.waitUntil(lambda: w.ws_buttons[ws].isChecked())
        assert (w.width(), w.height()) == size, ws
        if ws != "register":
            status = w.statusBar().currentMessage()
            assert "Photogrammetry" not in status
            w.status("Late Register result")
            assert w.statusBar().currentMessage() == status


@pytest.mark.rendering
def test_a_workspace_s_layout_is_kept_for_the_next_window(qtbot, window, qapp, tmp_path):
    from cloudet.gui.window import NewWindow

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    w.dockset.docks["compare"].close()  # the user's layout: Compare closed
    qtbot.waitUntil(w.dockset.docks["compare"].isHidden)
    w.set_workspace("mark")  # left: saved
    w.set_workspace("register")
    qtbot.waitUntil(lambda: w.pages.currentWidget() is w.view3d)
    assert not w.dockset.docks["compare"].isVisibleTo(w)
    w.close()
    w2 = NewWindow(w.project_state.view.root)
    w2.show()
    qtbot.waitUntil(lambda: w2.windowHandle().isExposed())
    assert not w2.dockset.docks["compare"].isVisibleTo(w2) and w2.dockset.docks["review"].isVisibleTo(w2)
    w2.close()



@pytest.mark.rendering
def test_a_floating_dock_follows_the_selection_comes_back_on_reset_and_from_off_screen(qtbot, window, qapp, tmp_path):
    from PySide6.QtCore import Qt

    from cloudet.gui.window import NewWindow

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    ds = w.dockset
    d = ds.docks["compare"]
    d.setFloating(True)
    d.move(300, 200)
    qtbot.waitUntil(d.isFloating)
    ds.mark("compare", "base and other", current=False)  # what it shows follows the selection, floating or not
    assert d.windowTitle() == "Compare" and "From the previous selection." in d.toolTip() and not ds.contents["compare"].isEnabled()
    w.reset_layout_action.trigger()  # Reset layout: back in the window
    qtbot.waitUntil(lambda: not d.isFloating())
    assert not d.isFloating() and w.dockWidgetArea(d) == Qt.BottomDockWidgetArea
    # a floating dock's place is kept for the next window
    d.setFloating(True)
    d.move(100, 100)
    qtbot.waitUntil(d.isFloating)
    w.close()
    assert not d.isVisible()  # floating docks close with the window
    from cloudet.gui.common.docks import DockSet

    calls = []
    real = DockSet.bring_back_lost
    DockSet.bring_back_lost = lambda self, workspace=None: (calls.append(1), real(self, workspace))[1]
    try:
        w2 = NewWindow(w.project_state.view.root)
        restored = len(calls)
        w2.show()
        qtbot.waitUntil(lambda: w2.windowHandle().isExposed())
    finally:
        DockSet.bring_back_lost = real
    assert restored >= 1 and len(calls) > restored  # on restoring the layout, and once the window is shown
    d2 = w2.dockset.docks["compare"]
    assert d2.isFloating()
    # its place on no screen now (a display taken away): docked into the window again
    d2.setGeometry(-20000, -20000, 300, 200)
    w2.dockset.bring_back_lost()
    assert not d2.isFloating()
    w2.close()


@pytest.mark.rendering
def test_the_review_s_figures_fit_the_review_dock_without_scrolling(qtbot, window, qapp):
    from PySide6.QtCore import Qt

    w = window
    w.show()
    qtbot.waitUntil(lambda: w.windowHandle().isExposed())
    w.dockset.raise_("review")
    dock = w.register_panes.review_dock
    qtbot.waitUntil(dock.isVisible)
    assert dock.widget() is w.register_panes.face_review
    split = w.register_panes.face_review.review.body_split
    assert split.orientation() == Qt.Horizontal
    w.addDockWidget(Qt.RightDockWidgetArea, dock)
    qtbot.waitUntil(lambda: split.orientation() == Qt.Vertical)
    assert split.orientation() == Qt.Vertical
    dock.setFloating(True)
    dock.resize(850, 450)
    qtbot.waitUntil(lambda: split.orientation() == Qt.Horizontal)
    assert split.orientation() == Qt.Horizontal
    dock.resize(370, 650)
    qtbot.waitUntil(lambda: split.orientation() == Qt.Vertical)
    assert split.orientation() == Qt.Vertical
    w.reset_layout()
    qtbot.waitUntil(lambda: split.orientation() == Qt.Horizontal)
    assert split.orientation() == Qt.Horizontal


def test_name_pattern_field_inserts_at_the_cursor_and_updates_the_preview(qtbot, qapp):
    from PySide6.QtWidgets import QDialog

    from cloudet.gui.register.name_rules_dialog import NameRulesDialog
    from support import instrument_name_rules
    from cloudet.data.store import CloudetSettings

    dlg = NameRulesDialog(None, CloudetSettings(name_rules=instrument_name_rules()),
                          ["ZBL1D21", "ZBL1-D21"])
    assert dlg.preview_table.item(0, 1).text() == "Block One › downstream flange"
    dlg.pattern.setPlainText("Z-{face}{num}")
    cursor = dlg.pattern.textCursor()
    cursor.setPosition(1)
    dlg.pattern.setTextCursor(cursor)
    dlg.token_buttons["sym"].click()
    assert dlg.pattern.toPlainText() == "Z{sym}-{face}{num}"
    wait_for_result(qtbot, lambda: dlg.preview_table.item(1, 1).text() == "Block One › downstream flange", timeout=30_000)
    assert dlg.preview_table.item(1, 2).text() == "21"
    assert dlg.preview_table.item(1, 3).text() == "rule"
    assert dlg.token_buttons["sym"].isEnabled()
    dlg.token_buttons["sym"].click()
    dlg.accept()
    assert dlg.result() != QDialog.Accepted
    assert "more than once" in dlg.pattern_error.text()
    for pattern, error in (("Z{symbol}", "Unknown"), ("Z{face}{num}", "must include")):
        dlg.pattern.setPlainText(pattern)
        dlg.accept()
        assert dlg.result() != QDialog.Accepted and error in dlg.pattern_error.text()
    dlg.pattern.setPlainText("Z{sym}-{face}{num}")
    dlg.accept()
    assert dlg.result() == QDialog.Accepted and not dlg.pattern_error.text()
    assert dlg.settings.name_rules.pattern == "Z{sym}-{face}{num}"
    assert dlg.settings.rules.pick_angle_mrad == 2.0
    assert dlg.settings.rules.same_plane_deg == dlg.settings.rules.circle_plane_deg == 10


@pytest.mark.rendering
def test_register_settings_controls_fit_or_scroll_at_the_users_window_size(qtbot, window, qapp):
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


def test_default_level_spacing_preserves_the_existing_split():
    from dataclasses import replace

    from cloudet.data.rules import RuleValues
    from cloudet.register.plane_levels import split_by_height

    points = _points()
    names = [name for name in points if name.startswith("ZBL1D")]
    xyz = np.asarray([points[name] for name in names])
    previous = [[names[i] for i in level] for level in split_by_height(xyz, level_mm=1.0)]
    current = propose_levels("D", names, xyz)
    assert current["parts"] == previous and current == propose_levels("D", names, xyz, values=RuleValues())
    assert propose_levels("D", names, xyz, values=replace(RuleValues(), step_gap_mm=1000)) is None


def test_register_apply_reports_one_actual_effect_per_changed_value(monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    import cloudet.gui.register.observation_rows as observations
    import cloudet.gui.register.overlap_rows as overlaps
    import cloudet.register.plane_levels as levels
    import cloudet.register.object_inputs_view as project
    import cloudet.data.objects as objects
    from cloudet.data import photogrammetry
    from cloudet.register import photo_matching as photo
    from cloudet.gui.register.settings import settings_effects
    from cloudet.data.store import CloudetSettings
    from cloudet.data.scans import ScanSet

    before = CloudetSettings()
    r, v = before.registration, before.rules
    after = replace(before,
        registration=replace(r, photogrammetry_match_mm=2.5, min_blocks=11, min_inliers=4000),
        rules=replace(v, photo_near_mm=1.7, circle_plane_mm=4., circle_plane_deg=11., step_gap_mm=4.,
                      step_plane_mm=2., step_parallel_deg=2., step_line_mm=3., suspect_p=.02, strong_p=.002,
                      same_plane_mm=4., same_plane_deg=11.))
    pairs = [SimpleNamespace(photo="P", marker="S", distance_mm=1.6)]
    monkeypatch.setattr(photogrammetry, "load_matches", lambda *_: SimpleNamespace(used_pairs=lambda: pairs))
    monkeypatch.setattr(photo, "match_project", lambda root, params, *, near_mm, save: (
        SimpleNamespace(used_pairs=lambda: [SimpleNamespace(photo="P", marker=str(params.photogrammetry_match_mm))])
        if not save else pytest.fail("a count must not save matches")))
    monkeypatch.setattr(project, "mark_faces", lambda root, *, values: [
        SimpleNamespace(key="face", circle_indices=(values.circle_plane_mm, values.circle_plane_deg))])
    monkeypatch.setattr(objects, "load_objects", lambda *_: object())
    monkeypatch.setattr(levels, "level_proposals", lambda objects, photo, rules: {
        "spacing": {"parallel": True, "levels_without_plane": []} if rules.step_gap_mm == 3 else None,
        "thickness": {"parallel": True, "levels_without_plane": []} if rules.step_plane_mm == 1 else None,
        "classified": {"parallel": rules.step_parallel_deg == 1, "levels_without_plane": [rules.step_line_mm]},
    })
    monkeypatch.setattr(overlaps, "overlap_rows", lambda edges, params, *a, **kw: [
        SimpleNamespace(pair="blocks", used_next=params.min_blocks <= 10),
        SimpleNamespace(pair="inliers", used_next=params.min_inliers <= 3000)])
    monkeypatch.setattr(observations, "observation_rows", lambda *a, **kw: [
        SimpleNamespace(key="suspect", p=.015, status="use"),
        SimpleNamespace(key="strong", p=.0015, status="use")])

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


def test_level_names_use_only_the_projects_rules():
    from cloudet.data.objects import Face, Objects
    from cloudet.register.plane_levels import level_proposals
    from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
    from cloudet.data.rules import RuleValues

    sample = {name.replace("ZBL1", "ZAA"): xyz for name, xyz in _points().items() if name.startswith("ZBL1D")}
    face = Face("D", "end", photo=tuple(sample))
    objects = Objects(unassigned=[face])
    assert "follows_name_rules" not in level_proposals(objects, sample, RuleValues())["D"]
    rule = NameRules((ObjectRule("Frame", ("AA",), (FaceRule("end", "D"),
                                                   FaceRule("end plate", "D", "21–24"))),), PATTERN)
    assert level_proposals(objects, sample, RuleValues(), name_rules=rule)["D"]["follows_name_rules"]
    wrong_alias = NameRules((ObjectRule("Frame", ("BB",), (FaceRule("end", "D"),)),), PATTERN)
    assert "follows_name_rules" not in level_proposals(objects, sample, RuleValues(), name_rules=wrong_alias)["D"]


@pytest.mark.rendering
def test_dock_help_resolves_the_hovered_tab_after_restore_and_reorder(qtbot, window, qapp, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QTabBar, QToolTip

    from cloudet.gui.window import NewWindow

    seen = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, text, *_: seen.append(text))

    def tab_for(win):
        for bar in win.findChildren(QTabBar):
            if not bar.isVisibleTo(win):
                continue
            for index in range(bar.count()):
                if bar.tabText(index) == "Compare" and bar.tabAt(bar.tabRect(index).center()) == index:
                    return bar, index
        return None

    def hover(win, move=False):
        qtbot.waitUntil(lambda: tab_for(win) is not None)
        bar, i = tab_for(win)
        if move and i:
            with qtbot.waitSignal(bar.tabMoved):
                bar.moveTab(i, 0)
            qtbot.waitUntil(lambda: tab_for(win) is not None)
            bar, i = tab_for(win)
        point = bar.tabRect(i).center()
        assert bar.tabAt(point) == i
        seen.clear()
        QApplication.sendEvent(bar, QHelpEvent(QEvent.ToolTip, point, bar.mapToGlobal(point)))
        assert seen and "Choose two solutions" in seen[-1]

    window.show()
    hover(window, move=True)
    window.reset_layout()
    hover(window)
    root = window.project_state.view.root
    window.close()
    again = NewWindow(root)
    try:
        again.show()
        hover(again)
        again.dockset.mark("compare", "first and second", current=False)
        hover(again)
        assert seen[-1] == "first and second\nFrom the previous selection. Choose two solutions to update it."
    finally:
        again.close()


@pytest.mark.rendering
def test_findings_reveal_each_observation_and_the_overlap(window, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QHeaderView

    w = window
    doc = w.project_state.view.registration
    doc["observations"][0]["test"] = {"p": 3e-10, "chi2": .3, "dof": 3}
    doc["edges"][0]["test"] = {"p": .0001, "chi2": .3, "dof": 6}
    doc["photogrammetry"] = {"points": [{"name": "ZBOXL11", "test": {"p": .006, "chi2": .3, "dof": 3}},
                                       *({"name": f"P{i}", "test": {"p": .4}} for i in range(47))]}
    w.register_panes.summary.fill()
    table = w.register_panes.summary.findings
    assert "Compare solutions…" not in w.register_panes.summary.buttons
    assert w.register_panes.summary.convergence.isHidden() and "uses:" not in w.register_panes.summary.solution.toolTip()
    assert "test" not in w.register_panes.table.HEADERS
    findings = w.register_panes.summary.cards["findings"].text()
    assert "OBSERVATIONS THAT DISAGREE" in findings
    assert "3 of 50 below p 0.01 · 2 below p 0.001" in findings
    assert "about 1 expected by chance at p 0.01" in findings
    assert [table.item(i, 0).text() for i in range(table.rowCount())] == ["cone", "ICP", "photo"]
    assert [table.item(i, 2).text() for i in range(table.rowCount())] == ["● 3e-10", "● 0.0001", "● 0.006"]
    assert table.horizontalHeader().sectionResizeMode(2) == QHeaderView.ResizeToContents
    assert table.horizontalHeader().sectionResizeMode(1) == QHeaderView.Stretch
    keys = {table.item(i, 0).data(Qt.UserRole)[0]: table.item(i, 0) for i in range(table.rowCount())}
    table.itemClicked.emit(keys["cone"])
    assert w.register_panes.table.kind == "cone" and w.register_panes.table.selected_keys() == [("cone", "scan_1", "T1")]
    table.itemClicked.emit(keys["ICP overlap"])
    assert w.register_panes.tabs.currentWidget() is w.register_panes.scans_tab.page and w.register_panes.scans_tab.current_pair() == ("scan_1", "scan_2")


@pytest.mark.rendering
def test_solution_with_no_test_values_has_only_the_explanation(window):
    doc = window.project_state.view.registration
    for row in doc["observations"] + doc["edges"]:
        row.pop("test")
    summary = window.register_panes.summary
    summary.fill()
    heading = summary.cards["findings"]
    assert "No test values in this solution (an Adjust makes them)." in heading.text()
    assert "0 of 0" not in heading.text() and "expected by chance" not in heading.text()
    assert summary.findings.isHidden()
    assert summary.findings.parentWidget() is heading.parentWidget() is summary.findings_card


@pytest.mark.rendering
def test_cone_shifts_show_all_estimated_positions_on_request(window):
    from PySide6.QtCore import Qt

    doc = window.project_state.view.registration
    doc["scans"] = {scan: {} for scan in ("a", "b", "c", "d", "e", "f", "g")}
    doc["device_positions"] = {"a": "pos-a", "b": "pos-a"}
    doc["params"] = {"cone_position_shifts": True}
    doc["cone_shifts"] = {
        scan: {"position": f"位置 {index}", "b_mm": [-magnitude, 0., 0.],
               "magnitude_mm": magnitude, "direction_sigma_mm": .104, "p": p}
        for scan, index, magnitude, p in (
            ("d", 4, .009, .3), ("a", 1, .050, .00994219), ("c", 3, .683, 3e-10),
            ("e", 5, .007, .7), ("f", 6, .101, .1))
    }
    summary = window.register_panes.summary
    summary.fill()
    card = summary.cone_shifts
    assert not card.isHidden()
    assert card.summary.text() == "Cones shifted at 5 of 6 positions — up to 683 µm (位置 3)"
    assert card.details.isHidden() and card.toggle.arrowType() == Qt.RightArrow
    card.toggle.click()
    assert not card.details.isHidden() and card.toggle.arrowType() == Qt.DownArrow
    table = card.table
    assert [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())] == [
        "position", "shift µm", "x", "y", "z", "±1σ µm", "p"]
    assert table.rowCount() == 5
    assert [table.item(0, i).text() for i in range(7)] == ["位置 3", "683", "−683", "+0", "+0", "104", "● 3e-10"]
    tip = table.horizontalHeaderItem(6).toolTip()
    assert "χ², 3 degrees of freedom" in tip and "Red: p < 0.001" in tip
    assert "Orange: 0.001 ≤ p < 0.01" in tip and "Grey: within the error (p ≥ 0.01)" in tip
    assert all(not table.item(0, i).toolTip() for i in range(table.columnCount()))
    table.sortItems(6, Qt.AscendingOrder)
    assert [table.item(i, 6).text() for i in range(5)] == [
        "● 3e-10", "● 0.0099", "● 0.1", "● 0.3", "● 0.7"]
    assert table.item(0, 6).foreground() != table.item(1, 6).foreground()
    assert table.item(0, 6).foreground() != table.item(4, 6).foreground()
    table.sortItems(1, Qt.AscendingOrder)
    assert [table.item(i, 1).text() for i in range(5)] == ["7", "9", "50", "101", "683"]
    card.toggle.click()
    assert card.details.isHidden()
    doc["cone_shifts"] = {}
    summary.fill()
    assert card.isHidden()


def test_mark_hit_uses_projected_distance_including_a_segment():
    from cloudet.gui.common.selection import nearest_mark

    targets = [
        ("face", [[0., 0., 0.]], False),
        ("arrow", [[-.8, .5, 0.], [.8, .5, 0.]], True),
        ("behind", [[0., 0., 2.]], False),
    ]
    for where, expected in (((100, 100), "face"), ((100, 50), "arrow"), ((100, 65), None)):
        assert nearest_mark(targets, np.eye(4), (200, 200), where) == expected


def test_returning_to_press_position_does_not_turn_a_drag_into_a_click(qtbot):
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QWidget

    from cloudet.gui.common.selection import MarkSelection

    viewport = QWidget()
    qtbot.addWidget(viewport)
    received = []
    target = object()
    gesture = MarkSelection(viewport, lambda: target, lambda _point, selected: received.append(selected))
    viewport.show()
    start = QPoint(20, 20)

    def move(position):
        point = QPointF(position)
        event = QMouseEvent(QEvent.MouseMove, point, point, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(viewport, event)

    with qtbot.assertNotEmitted(gesture.clicked):
        qtbot.mousePress(viewport, Qt.LeftButton, pos=start)
        move(start + QPoint(20, 0))
        move(start)
        qtbot.mouseRelease(viewport, Qt.LeftButton, pos=start)
    assert not received


@pytest.mark.rendering
def test_open_and_close_preserve_legacy_project_records(qapp, tmp_path):
    from cloudet.gui.window import NewWindow
    from cloudet.core.plyio import write_ply_xyz

    project = tmp_path / "project"
    project.mkdir()
    write_ply_xyz(project / "a.ply", _walls(40, 5.0))
    (project / "scans.json").write_text(json.dumps({
        "version": 1, "scans": [{"id": "a", "cloud": "a.ply", "fixed": True, "position": "Base"}],
    }))
    (project / "settings.json").write_text('{"version": 1, "rules": {}}')

    def snapshot():
        return {p.relative_to(project): (p.stat().st_mtime_ns, p.read_bytes())
                for p in project.rglob("*") if p.is_file()}

    before = snapshot()
    w = NewWindow(project)
    try:
        assert not w.files.read_only
        by_id = w.project_state.view.scans.get("a").position_id
        assert by_id and w.project_state.view.scans.position_name(by_id) == "Base"
        assert not w.errors
    finally:
        w.close()
    assert snapshot() == before



@pytest.mark.rendering
def test_review_spread_setting_updates_the_current_face(qtbot, window, qapp):
    from types import SimpleNamespace

    from cloudet.data.store import load_settings

    w = window
    view = w.register_panes.face_review
    view.look = object()
    view.review.face = SimpleNamespace(mad_um=52)
    view.refresh_spread_warning()
    assert "52 µm (suspect)" in view.head.toolTip()
    w.register_panes.tabs.setCurrentWidget(w.register_panes.register_settings.page)
    settings = w.register_panes.register_settings
    control = settings.editors["v", "review_suspect_mad_um"]
    assert control.value() == 40
    control.setValue(60)
    assert load_settings(w.project_state.view.root).rules.review_suspect_mad_um == 40
    messages = []
    w.statusBar().messageChanged.connect(messages.append)
    settings.apply_btn.click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=30_000)
    assert any("new spread threshold" in message for message in messages), messages
    assert load_settings(w.project_state.view.root).rules.review_suspect_mad_um == 60
    assert "suspect" not in view.head.toolTip()



def test_a_line_cannot_set_the_reference_for_proposed_levels():
    line = [(x, 0, 0) for x in (-100, -50, 0, 50, 100)]
    plane = [(x, y, 13) for x in (-50, 50) for y in (-15, 15)]
    points = line + plane
    names = [f"point_{number}" for number in range(len(points))]
    assert propose_levels("face", names, np.asarray(points, float)) is None
