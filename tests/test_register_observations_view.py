from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from photo_testbed import qapp, sample_edges
from photo_testbed import make_photo_window
from register_view_testbed import window


def test_overlap_rows_say_what_the_next_adjust_does_and_where_the_adjustment_in_use_differs():
    from cloudet.gui.register.overlap_rows import overlap_rows
    from cloudet.data.settings import RegistrationParams
    from cloudet.data.overlap_exclusions import EdgeExclusion

    edges = sample_edges({("scan_8", "scan_11"): (40, 9000), ("scan_13", "scan_12"): (30, 8000),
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


@pytest.mark.rendering
def test_the_frame_shows_the_run_the_summary_and_the_observations(window):
    w = window
    assert "adjustment of 2026-12-01" in w.solution_label.text() and "scan_1 fixed" in w.solution_label.toolTip() and w.frame_label.isHidden()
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
