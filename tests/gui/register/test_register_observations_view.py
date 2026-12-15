from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from cloudet.gui.register.position_overview import ALL_POSITIONS
from tests.support.photo_testbed import qapp, sample_edges
from tests.support.window_actions import table_rows
from tests.support.photo_testbed import make_photo_window
from tests.support.register_view_testbed import window


@pytest.fixture
def overlap_row_examples():
    from cloudet.gui.register.overlap_rows import overlap_rows
    from cloudet.data.settings import RegistrationParams
    from cloudet.data.overlap_exclusions import EdgeExclusion

    overlaps = sample_edges({("scan_8", "scan_11"): (40, 9000), ("scan_13", "scan_12"): (30, 8000),
                             ("scan_5", "scan_13"): (2, 1300), ("scan_4", "scan_3"): (20, 1300)})
    document = {"edges": [{"source": "scan_8", "target": "scan_11", "used": True, "chi2": 23.0, "dof": 6,
                           "test": {"chi2": 25.3, "dof": 6, "p": 3e-4}},
                          {"source": "scan_13", "target": "scan_12", "used": True, "chi2": 6.0, "dof": 6}]}
    exclusions = [EdgeExclusion(("scan_12", "scan_13"), "target cell", "2026-11-28")]
    return {row.pair: row for row in overlap_rows(overlaps, RegistrationParams(), exclusions, document)}


def test_no_row_without_overlap(overlap_row_examples):
    """No row is shown for scans without overlap."""
    assert ("scan_1", "scan_9") not in overlap_row_examples


def test_used_overlap_shows_the_saved_fit(overlap_row_examples):
    row = overlap_row_examples["scan_8", "scan_11"]
    assert row.used_next and row.flag() == "✓ · p 0.0003"
    assert row.chi2_dof == pytest.approx(23 / 6) and row.blocks == 40


def test_exclusion_shows_next_adjustment(overlap_row_examples):
    """Excluded overlap distinguishes the next adjustment."""
    row = overlap_row_examples["scan_13", "scan_12"]
    assert row.excluded and not row.used_next and row.differs and row.flag() == "✗ left out"
    assert row.why == "excluded 2026-11-28: target cell"


@pytest.mark.parametrize(("pair", "reason"), [
    (("scan_5", "scan_13"), "too few overlap blocks (2 / 10 required)"),
    (("scan_4", "scan_3"), "too few matching overlap points (1,300 / 3,000 required)"),
])
def test_card_explains_acceptance_rule(overlap_row_examples, pair, reason):
    """Overlap below the acceptance threshold explains the rule."""
    row = overlap_row_examples[pair]
    assert not row.used_next and not row.excluded
    assert row.flag() == "rule: " + reason


@pytest.mark.rendering
def test_solution_help_names_frame(window):
    """The solution label includes the frame in its help."""
    assert "adjustment of 2026-12-01" in window.solution_label.text()
    assert "scan_1 fixed" in window.solution_label.toolTip()
    assert window.frame_label.isHidden()


@pytest.mark.rendering
def test_summary_does_not_repeat_inputs(window):
    """Summary names the solution without repeating its inputs."""
    summary = window.register_panes.summary
    assert summary.convergence.isHidden()
    assert "uses:" not in summary.solution.toolTip()
    assert summary.solution.text().startswith("Solution shown:")
    assert len(summary.solution.text().split("<br>")) <= 4


@pytest.mark.rendering
def test_fit_card_help_lists_weights(window):
    """Fit card lists weight scales in its help."""
    fit = window.register_panes.summary.cards["overall_fit"]
    assert "OVERALL FIT" in fit.text()
    assert "cones 1.030" in fit.toolTip() and "ICP overlaps 0.890" in fit.toolTip()


@pytest.mark.rendering
def test_unfiltered_table_shows_all_types(window):
    """Unfiltered table shows each observation type."""
    table = window.register_panes.table.table
    kinds = [row[1] for row in table_rows(table)]
    assert kinds.count("cone") == 2 and kinds.count("ICP overlap") == 1 and kinds.count("photogrammetry") > 10


@pytest.mark.rendering
def test_overlap_pair_has_no_point_sigma(window):
    """Overlap filter shows the pair without a point sigma."""
    observations = window.register_panes.table
    observations.set_kind("ICP overlap")
    table = observations.table
    rows = table_rows(table)
    assert len(rows) == 1 and rows[0][2] == "1 ↔ 2"
    assert rows[0][5] == "—"


@pytest.mark.rendering
def test_cone_filter_shows_the_default_sigma(window):
    observations = window.register_panes.table
    observations.set_kind("cone")
    assert table_rows(observations.table)[0][5] == "0.03 (file default)"


@pytest.mark.rendering
def test_cleared_rows_stay_clear(window):
    """Explicitly deselected observations do not come back on refresh."""
    observations = window.register_panes.table
    observations.set_kind("cone")
    records = [row.key for row in observations.visible_observations]
    assert observations.select_keys(records) == 2

    observations.table.selectionModel().clearSelection()
    observations.fill()

    assert observations.selected_keys() == []


@pytest.mark.rendering
def test_filter_retains_hidden_rows(window, monkeypatch):
    """A filter hides the selected rows until they are visible again."""
    observations = window.register_panes.table
    observations.set_kind("cone")
    records = [row.key for row in observations.visible_observations]
    assert observations.select_keys(records) == 2

    def unexpected_read(*args, **kwargs):
        pytest.fail("Changing the filter should not reload observations")

    monkeypatch.setattr("cloudet.gui.register.observations.load_observation_rows", unexpected_read)
    observations.set_kind("photogrammetry")
    observations.set_kind(None)

    assert set(observations.selected_keys()) == set(records)


@pytest.mark.rendering
@pytest.mark.parametrize("kind, labels", [
    ("ICP overlap", set()),
    ("cone", {"Edit table…", "Import…"}),
    ("photogrammetry", {"Edit table…", "Read file…"}),
    ("sticker", set()),
])
def test_input_buttons_follow_filter(window, kind, labels):
    """Input buttons match the observation filter."""
    observations = window.register_panes.table
    observations.set_kind(kind)
    assert {label for label, (button, _) in observations.input_buttons.items() if button.isVisibleTo(window)} == labels


@pytest.mark.rendering
def test_header_explains_posterior_sigma(window):
    """Observation header explains the post adjustment sigma."""
    assert "σ obs / √(weight scale)" in window.register_panes.table.table.horizontalHeader().toolTip()


@pytest.mark.rendering
def test_return_from_mark_restores_docks(window):
    """Returning from mark restores the register docks."""
    window.set_workspace("mark")
    assert window.pages.currentWidget() is window.view3d
    assert window.mark_page.isVisibleTo(window)
    assert all(not window.dockset.docks[name].isVisibleTo(window) for name in window.dockset.names_of("register"))
    window.set_workspace("register")
    assert window.pages.currentWidget() is window.view3d and window.dockset.docks["observations"].isVisibleTo(window)
    tabs = window.register_panes.tabs
    assert [tabs.tabText(index) for index in range(tabs.count())] == ["Objects", "Positions", "Solutions", "Settings"]


@pytest.mark.rendering
def test_positions_hide_empty_detail(window):
    """The overview leaves space for the tree when there is no detail."""
    panes = window.register_panes
    positions = panes.scans_tab
    panes.tabs.setCurrentWidget(positions.page)
    tree = positions.tree
    model = tree.model()
    overview = model.index_for_branch(ALL_POSITIONS)
    tree.setCurrentIndex(overview)
    assert panes.card_box.isHidden()
    tree.setCurrentIndex(model.index_for_branch(("scan", "scan_1")))
    assert not panes.card_box.isHidden()
    tree.setCurrentIndex(overview)
    assert panes.card_box.isHidden()


@pytest.mark.rendering
def test_overlaps_are_left_out_with_a_reason(window, qapp, monkeypatch):
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    st = w.register_panes.scans_tab
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.siblingAtColumn(1).data() == "✓ · p 0.3"
    st.tree.setCurrentIndex(item)
    assert "OVERLAP 1 ↔ 2" in st.overlap_card.details.summary.text() and "20 blocks" in st.overlap_card.details.summary.toolTip()  # the ICP's settings: on hovering
    assert len(st.overlap_card.details.summary.text().split("<br>")) == 3  # OVERLAP · ICP · test
    assert "χ²/dof" in st.overlap_card.details.summary.text() and ", p " in st.overlap_card.details.summary.text()
    assert w.register_panes.scans_tab.overlap_card.details.use is not None and w.register_panes.scans_tab.overlap_card.details.use.isChecked()  # the card's use: the table's check box
    st.exclude(("scan_1", "scan_2"), "mirror faces only")
    assert [e.reason for e in load_edge_exclusions(w.project_state.view.root)] == ["mirror faces only"]
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.siblingAtColumn(1).data() == "✗ left out"  # the use and the p only: no "*"
    st.tree.setCurrentIndex(item)
    assert "left out · the solution used it" in st.overlap_card.details.summary.text()  # in words
    assert "Adjust now: left out (use unticked" in st.overlap_card.details.summary.toolTip()
    assert "left out" not in w.register_panes.summary.solution.toolTip()
    st.include(("scan_1", "scan_2"))
    assert load_edge_exclusions(w.project_state.view.root) == []
    item = st.items[("scan_1", ("scan_1", "scan_2"))]
    assert item.siblingAtColumn(1).data() == "✓ · p 0.3"


@pytest.fixture
def window_with_findings(window):
    doc = window.project_state.view.registration
    doc["observations"][0]["test"] = {"p": 3e-10, "chi2": .3, "dof": 3}
    doc["edges"][0]["test"] = {"p": .0001, "chi2": .3, "dof": 6}
    doc["photogrammetry"] = {"points": [{"name": "ZBOXL11", "test": {"p": .006, "chi2": .3, "dof": 3}},
                                       *({"name": f"P{i}", "test": {"p": .4}} for i in range(47))]}
    window.register_panes.summary.fill()
    return window


@pytest.mark.rendering
def test_findings_sort_by_probability(window_with_findings):
    """Significant observations are listed in p order."""
    window = window_with_findings
    summary = window.register_panes.summary
    table = summary.findings
    assert "Compare solutions…" not in summary.buttons
    assert summary.convergence.isHidden() and "uses:" not in summary.solution.toolTip()
    assert "test" not in window.register_panes.table.HEADERS
    findings = summary.cards["findings"].text()
    assert "OBSERVATIONS THAT DISAGREE" in findings
    assert "3 of 50 below p 0.01 · 2 below p 0.001" in findings
    assert "about 1 expected by chance at p 0.01" in findings
    assert [table.model().index(row, 0).data() for row in range(table.model().rowCount())] == ["cone", "ICP", "photo"]
    assert [table.model().index(row, 2).data() for row in range(table.model().rowCount())] == ["● 3e-10", "● 0.0001", "● 0.006"]


@pytest.mark.rendering
def test_findings_show_full_probability(window_with_findings):
    """Findings keep the full p column visible."""
    from PySide6.QtWidgets import QHeaderView

    header = window_with_findings.register_panes.summary.findings.horizontalHeader()
    assert header.sectionResizeMode(2) == QHeaderView.ResizeToContents
    assert header.sectionResizeMode(1) == QHeaderView.Stretch


def _choose_finding(window, kind):
    from PySide6.QtCore import Qt

    table = window.register_panes.summary.findings
    model = table.model()
    index = next(model.index(row, 0) for row in range(model.rowCount())
                 if table.record_at(model.index(row, 0)).kind == kind)
    table.clicked.emit(index)


@pytest.mark.rendering
def test_cone_finding_selects_observation(window_with_findings):
    """Choosing a cone finding selects its observation."""
    window = window_with_findings
    _choose_finding(window, "cone")
    observations = window.register_panes.table
    assert observations.kind == "cone"
    assert observations.selected_keys() == [("cone", "scan_1", "T1")]


@pytest.mark.rendering
def test_overlap_finding_selects_pair(window_with_findings):
    """Choosing an overlap finding selects its pair."""
    window = window_with_findings
    _choose_finding(window, "ICP overlap")
    panes = window.register_panes
    assert panes.tabs.currentWidget() is panes.scans_tab.page
    assert panes.scans_tab.current_pair() == ("scan_1", "scan_2")


@pytest.mark.rendering
def test_no_tests_show_explanation(window):
    """Solution with no test values has only the explanation."""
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
def test_cone_table_shows_all_estimates(window):
    """Cone shifts show all estimated positions on request."""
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
    assert [table.model().headerData(i, Qt.Horizontal) for i in range(table.model().columnCount())] == [
        "position", "shift µm", "x", "y", "z", "uncertainty", "p"]
    assert table.model().rowCount() == 5
    assert [table.model().index(0, i).data() for i in range(7)] == ["位置 3", "683", "−683", "+0", "+0", "104", "● 3e-10"]
    tip = table.model().headerData(6, Qt.Horizontal, Qt.ToolTipRole)
    assert "χ², 3 degrees of freedom" in tip and "Red: p < 0.001" in tip
    assert "Orange: 0.001 ≤ p < 0.01" in tip and "Grey: within the error (p ≥ 0.01)" in tip
    assert all(not table.model().index(0, i).data(Qt.ToolTipRole) for i in range(table.model().columnCount()))
    table.sortByColumn(6, Qt.AscendingOrder)
    assert [table.model().index(i, 6).data() for i in range(5)] == [
        "● 3e-10", "● 0.0099", "● 0.1", "● 0.3", "● 0.7"]
    assert table.model().index(0, 6).data(Qt.ForegroundRole) != table.model().index(1, 6).data(Qt.ForegroundRole)
    assert table.model().index(0, 6).data(Qt.ForegroundRole) != table.model().index(4, 6).data(Qt.ForegroundRole)
    table.sortByColumn(1, Qt.AscendingOrder)
    assert [table.model().index(i, 1).data() for i in range(5)] == ["7", "9", "50", "101", "683"]
    card.toggle.click()
    assert card.details.isHidden()
    doc["cone_shifts"] = {}
    summary.fill()
    assert card.isHidden()
