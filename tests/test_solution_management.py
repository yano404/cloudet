from __future__ import annotations

import os
import numpy as np
import pytest

pytest.importorskip("open3d")

from window_actions import wait_for_result
from adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls


@pytest.mark.rendering
def test_solutions_sit_side_by_side_and_measure_is_unchanged_until_used(qtbot, adjusted, qapp):
    from PySide6.QtCore import Qt

    from cloudet.register.solution_store import measure_solution, solution_names
    from cloudet.data.solutions import load_solutions
    from cloudet.data.registration_files import load_registration, load_transforms, transforms_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    base = adjust_and_save(w, qtbot, "base")
    assert transforms_path(w.project_state.view.root).read_bytes() == before  # a solution saved: Measure's file unchanged
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert "" in w.register_panes.solutions_tab.items and base in w.register_panes.solutions_tab.items  # the one in use without a record: a row
    w.register_panes.scans_tab.exclude(("a", "c"), "a solution without it")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    other = adjust_and_save(w, qtbot, "no a–c")
    assert transforms_path(w.project_state.view.root).read_bytes() == before
    sols = {r.id: r for r in load_solutions(w.project_state.view.root)}
    assert not hasattr(sols[other], "parent") and "parent" not in sols[other].to_json()  # side by side
    assert solution_names(w.project_state.view.root) == {base: "base", other: "no a–c"}
    assert sols[other].extra["excluded_edges"][0]["scans"] == ["a", "c"]
    w.register_panes.solutions_tab.refresh()
    it = w.register_panes.solutions_tab.items[other]
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME

    assert it.parent() is None and it.data(NAME, INPUTS_MARK) == ""
    header = w.register_panes.solutions_tab.tree.headerItem()
    assert [header.text(i) for i in range(w.register_panes.solutions_tab.tree.columnCount())] == [
        "", "solution", "cones", "stickers", "ICP", "photo", "cone\nshift", "frame"]
    assert it.text(4) == "✓" and it.text(5) == "" and it.text(7) == "a"
    assert "Left out: overlap a–c" in it.toolTip(4) and "Held σ: " in it.toolTip(7)
    assert "Measure uses" in header.toolTip(0) and w.register_panes.solutions_tab.radios[""].isChecked()
    # two chosen: compared
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    w.register_panes.solutions_tab.tree.clearSelection()
    w.register_panes.solutions_tab.items[base].setSelected(True)
    w.register_panes.solutions_tab.items[other].setSelected(True)
    assert w.registration.compare_pair() == (base, other)
    w.registration.compare()
    assert w.statusBar().currentMessage() == "Comparing base and no a–c …"
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    cv = w.register_panes.compare_view
    table = _assert_comparison_table(cv)
    other_sid = _inspect_comparison_marks(w, qtbot, cv, table)
    # another alignment: the same scan stays chosen (its row moves), the 3D view colours that one; the tab kept
    cv.tabs.setCurrentIndex(2)
    cv.align.setCurrentText("the fixed scan")
    assert cv.align.currentText() == "the fixed scan" and "axes of base" in cv.moved_head.text()
    assert cv.tabs.currentIndex() == 2
    assert cv.chosen() == other_sid and w.placed_view.content.selected_scan == other_sid
    assert table.item(table.currentRow(), 0).data(Qt.UserRole) == other_sid
    cv.align.setCurrentText("all scans")
    assert "base and no a–c" in w.register_panes.compare_dock.toolTip() and "From the previous selection." not in w.register_panes.compare_dock.toolTip()
    w.register_panes.solutions_tab.tree.clearSelection()
    w.register_panes.solutions_tab.items[other].setSelected(True)  # another pair chosen (other against the one in use)
    assert "From the previous selection." in w.register_panes.compare_dock.toolTip() and not w.register_panes.compare_view.isEnabled()
    w.register_panes.solutions_tab.items[base].setSelected(True)
    assert "From the previous selection." not in w.register_panes.compare_dock.toolTip() and w.register_panes.compare_view.isEnabled()
    chosen = w.register_panes.solutions_tab.chosen()
    # the Compare dock is seen from every tab: a row chosen there leaves another tab's 3D view and clicks alone
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    assert getattr(w.placed_view.content, "on_pick", None) is None and "Compare" not in getattr(w.placed_view.content, "label", "")
    table.selectRow(table.rowCount() - 1)
    assert getattr(w.placed_view.content, "on_pick", None) is None and "Compare" not in getattr(w.placed_view.content, "label", "")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert w.register_panes.solutions_tab.chosen() == chosen
    assert set(w.registration.compare_pair()) == {base, other} and w.register_panes.compare_view.isEnabled()
    assert "From the previous selection." not in w.register_panes.compare_dock.toolTip()
    table.selectRow(0)
    assert w.placed_view.content.transforms is cv.res["align"]["Ta"] and w.placed_view.content.on_pick == cv.picked
    # its Measure radio chosen: transforms.json becomes the solution's; the one before kept as previous. Measure has
    # no results here: switched without asking
    asked = []
    w.dialogs.run = lambda dlg: asked.append(dlg) or accepted_dialog_result()
    w.register_panes.solutions_tab.radios[other].click()
    assert not asked
    assert load_registration(w.project_state.view.root)["adjustment_id"] == sols[other].extra["adjustment_id"]
    T = load_transforms(w.project_state.view.root)
    kept = load_registration(w.project_state.view.root, other)["transforms"]
    assert all(np.allclose(T[s], np.asarray(v)) for s, v in kept.items())
    assert measure_solution(w.project_state.view.root) == other
    assert (w.project_state.view.root / "registration" / "previous" / "transforms.json").read_bytes() == before
    assert "Solution: <b>no a–c" in w.solution_label.text()
    st = w.register_panes.solutions_tab
    assert st.radios[other].isChecked() and not st.radios[base].isChecked()
    st.radios[base].click()
    assert not asked and measure_solution(w.project_state.view.root) == base
    # one chosen: compared with the one Measure uses
    w.register_panes.solutions_tab.tree.clearSelection()
    w.register_panes.solutions_tab.items[other].setSelected(True)
    w.register_panes.solutions_tab.tree.setCurrentItem(w.register_panes.solutions_tab.items[other])
    assert w.registration.compare_pair() == (base, other)


def _assert_comparison_table(cv):
    from PySide6.QtCore import Qt

    # above the tabs: what differs, align by, the common shift; three tabs, Scans moved first
    assert "no a–c: " in cv.head.text() and "left out overlap a–c" in cv.head.text()
    assert cv.common.text().startswith("common shift:") and "(removed)" not in cv.common.text()
    assert "removed before" in cv.common.toolTip()
    assert "common shift" not in cv.align.toolTip() and "aligned by" not in cv.common.text()
    assert not cv.moved.horizontalHeader().stretchLastSection()
    assert [cv.tabs.tabText(i) for i in range(cv.tabs.count())] == ["Scans moved", "Left out", "Weights"]
    assert cv.tabs.currentIndex() == 0
    table = cv.moved
    heads = [table.horizontalHeaderItem(j).text() for j in range(table.columnCount())]
    assert heads == ["scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"]
    assert cv.moved_head.text() == "no a–c − base · axes of base · translation µm, rotation µrad (right-handed)"
    sizes = {table.item(i, 0).data(Qt.UserRole): float(table.item(i, 1).text()) for i in range(table.rowCount())}
    for sid, d, r in cv.res["moves"].moves:
        assert sizes[sid] == pytest.approx(round(float(np.linalg.norm(d))), abs=0.5)
        row = next(i for i in range(table.rowCount()) if table.item(i, 0).data(Qt.UserRole) == sid)
        for col, value in zip((2, 3, 4, 6, 7, 8), (*d, *r)):
            assert table.item(row, col).text() == f"{value:+.0f}".replace("-", "−")
            assert table.item(row, col).textAlignment() & Qt.AlignRight
            assert not table.item(row, col).toolTip()
    vals = [float(table.item(i, 1).text()) for i in range(table.rowCount())]
    assert vals == sorted(vals, reverse=True)  # largest translation first
    table.sortItems(5, Qt.DescendingOrder)
    rot = [float(table.item(i, 5).text()) for i in range(table.rowCount())]
    assert rot == sorted(rot, reverse=True)
    lo = [[cv.left.item(i, j).text() for j in range(3)] for i in range(cv.left.rowCount())]
    i = next(k for k, c in enumerate(lo) if c[0] == "overlap a ↔ c")
    assert "/" in lo[i][1] and float(lo[i][2]) >= 0  # observation · χ²/dof · p only
    assert [cv.weights.horizontalHeaderItem(j).text() for j in range(3)] == ["type", "σ · base", "σ · no a–c"]
    return table



def _inspect_comparison_marks(window, qtbot, compare, table):
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtGui import QResizeEvent

    # the 3D view: grey scans behind, an arrow per scan and its rotation's axis and arc, the scales written
    scene = window.placed_view.content
    assert scene.scan_opacity == 1.0 and scene.scan_stride == 4
    assert scene.uniform_scan_colour and scene.transforms and scene.arrows and scene.strokes
    assert "arrow: translation ×" in scene.label and "µrad = 90°" in scene.label and "axes of base" in scene.label
    assert {arrow.colour for arrow in scene.arrows} == {stroke.colour for stroke in scene.strokes} == {"#193b78"}
    assert {tip.colour for tip in scene.tips} == {"#193b78"}
    from cloudet.gui.register.comparison_marks import comparison_marks

    marks, _, _, _ = comparison_marks(compare.res)
    for _, center, _, axis, arc, _, _ in marks:
        if len(arc):
            assert len(axis) == 4
            assert any(np.array_equal(stroke.points, [center, arc[0]]) for stroke in scene.strokes)
    # a row chosen: its scan coloured, its marks thicker; a click on a scan in 3D chooses its row
    table.selectRow(0)
    sid0 = table.item(0, 0).data(Qt.UserRole)
    assert window.placed_view.content.selected_scan == sid0 and any(arrow.width > 1.5 for arrow in window.placed_view.content.arrows)
    focused = window.placed_view.content
    assert {stroke.colour for stroke in focused.strokes} == {"#193b78", "#c45a12"}
    assert [point.colour for point in focused.points].count("#c45a12") == 1
    other_sid = table.item(1, 0).data(Qt.UserRole)
    plotter = window.view3d.plotter
    if plotter is not None:
        from unittest.mock import patch

        scene_view = window.view3d.scene
        wait_for_result(qtbot, lambda: window.placed_view.reads.worker is None and scene_view.actors_for("scan", other_sid), timeout=60_000)
        actor, = scene_view.actors_for("scan", other_sid)
        with (patch.object(plotter, "add_points", side_effect=AssertionError("selection uploaded points")),
              patch.object(plotter, "render", wraps=plotter.render) as render):
            compare.picked(other_sid)
            render.assert_called_once()
        assert scene_view.actors_for("scan", other_sid) == (actor,)
        assert actor.GetProperty().GetOpacity() == 1.0
        assert actor.GetMapper().GetInput().GetNumberOfPoints() == (len(window.placed_view.points[other_sid]) + 3) // 4
        from pyvista import Color

        _, actor_label = scene_view.actors_for("point", other_sid)
        label = actor_label.GetTextProperty()
        assert label.GetBackgroundOpacity() == 0.0 and not label.GetFrame()
        assert label.GetColor() == pytest.approx(Color("#c45a12").float_rgb)
        assert window.view3d.scene.foreground.renderer.GetLayer() > plotter.renderer.GetLayer()
        assert window.view3d.scene.foreground.renderer.GetActiveCamera() == plotter.renderer.GetActiveCamera()
        assert not window.view3d.scene.foreground.renderer.GetPreserveDepthBuffer()
        assert plotter.renderer.axes_widget.GetEnabled()
        assert window.view3d.axes.GetXAxisLabelText() == "X"
        extents = []
        for size in (QSize(640, 250), QSize(260, 500)):
            window.view3d.eventFilter(plotter, QResizeEvent(size, plotter.size()))
            _, _, x, y = plotter.renderer.axes_widget.GetViewport()
            extents.append((x * size.width(), y * size.height()))
        assert extents[0] == pytest.approx(extents[1])
        assert extents[0][0] == pytest.approx(extents[0][1])
        window.view3d.eventFilter(plotter, QResizeEvent(plotter.size(), plotter.size()))
    else:
        compare.picked(other_sid)
    assert table.item(table.currentRow(), 0).data(Qt.UserRole) == other_sid
    return other_sid


@pytest.mark.rendering
def test_a_solution_s_name_is_edited_in_its_cell_and_a_name_taken_is_refused(qtbot, adjusted, qapp):
    from cloudet.data.registration_files import ACTIVE_SOLUTION
    from cloudet.register.solution_store import measure_solution, solution_names

    w = adjusted
    base = adjust_and_save(w, qtbot, "base")
    other = adjust_and_save(w, qtbot, "other")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    st.items[other].setText(1, "second")  # as an edit in the cell commits it
    assert solution_names(w.project_state.view.root)[other] == "second"
    w.actions.raise_errors = False  # the edit's refusal is said (as the window says it), not raised
    st.items[other].setText(1, "base")  # a name taken: refused, the cell back
    w.actions.raise_errors = True
    assert any("another solution is called 'base'" in e for e in w.actions.errors)
    assert solution_names(w.project_state.view.root)[other] == "second" and st.items[other].text(1) == "second"
    # the one in use without a record, named: kept as a solution with that name; Measure still uses it
    assert ACTIVE_SOLUTION in st.items
    st.items[ACTIVE_SOLUTION].setText(1, "first")
    names = solution_names(w.project_state.view.root)
    sid = next(k for k, v in names.items() if v == "first")
    assert measure_solution(w.project_state.view.root) == sid and ACTIVE_SOLUTION not in st.items and st.radios[sid].isChecked()


def accepted_dialog_result():
    from PySide6.QtWidgets import QDialog

    return QDialog.Accepted


@pytest.mark.rendering
def test_a_run_whose_inputs_changed_is_marked(qtbot, adjusted, qapp):
    w = adjusted
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME
    from cloudet.data.markers import MarkerSet, Observation, save_markers

    rid = adjust_and_save(w, qtbot, "base")
    w.register_panes.scans_tab.exclude(("b", "c"), "for the next trial")  # the run records its own overlaps left out: not stale
    w.register_panes.summary.boxes["hold_sticker_normal"].setChecked(True)  # nor the next Adjust's settings
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert w.register_panes.solutions_tab.items[rid].data(NAME, INPUTS_MARK) == ""
    save_markers(w.project_state.view.root, MarkerSet([Observation("a", "T1", (1.0, 2.0, 3.0))], sigma_mm=0.03))
    w.register_panes.solutions_tab.refresh()
    assert w.register_panes.solutions_tab.items[rid].data(NAME, INPUTS_MARK) == "⚠"
    assert "Inputs changed" in w.register_panes.solutions_tab.items[rid].toolTip(NAME)


@pytest.mark.rendering
def test_use_in_measure_is_refused_for_a_solution_that_is_not_whole(qtbot, adjusted, qapp):
    from cloudet.register.solution_store import use_in_measure
    from cloudet.data.registration_files import covariance_path, transforms_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    rid = adjust_and_save(w, qtbot, "base")
    covariance_path(w.project_state.view.root, rid).unlink()
    with pytest.raises((OSError, ValueError)):
        use_in_measure(w.project_state.view.root, rid)
    assert transforms_path(w.project_state.view.root).read_bytes() == before


@pytest.mark.rendering
def test_use_in_measure_cut_short_leaves_one_whole_solution_in_use(qtbot, adjusted, qapp):
    from cloudet.register.solution_store import use_in_measure
    from cloudet.data.files import track_publications
    from cloudet.data.registration_files import covariance_path, load_registration, transforms_path

    w = adjusted
    before = transforms_path(w.project_state.view.root).read_bytes()
    old_id = load_registration(w.project_state.view.root)["adjustment_id"]
    rid = adjust_and_save(w, qtbot, "base")
    copies = []

    def failing(src, dst):  # the second file put in use fails (the disk is full, …)
        if dst.parent == transforms_path(w.project_state.view.root).parent:
            copies.append(dst.name)
            if len(copies) == 2:
                raise OSError("disk full")

    with track_publications(failing), pytest.raises(OSError):
        use_in_measure(w.project_state.view.root, rid)
    doc = load_registration(w.project_state.view.root)
    with np.load(covariance_path(w.project_state.view.root)) as z:
        assert str(z["adjustment_id"]) == doc["adjustment_id"] == old_id  # the one before, whole
    assert transforms_path(w.project_state.view.root).read_bytes() == before


@pytest.mark.rendering
def test_a_name_taken_is_refused_before_the_solution_is_written(qtbot, adjusted, qapp):
    from cloudet.data.solutions import load_solutions
    from cloudet.gui.common.errors import UserError

    w = adjusted
    adjust_and_save(w, qtbot, "base")
    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)
    from PySide6.QtWidgets import QInputDialog

    def answer(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue("base")
        return 1
    w.dialogs.run = answer
    with pytest.raises(UserError, match="another solution is called"):
        w.files.save_solution()
    assert len(load_solutions(w.project_state.view.root)) == 1 and w.project_state.view.pending is not None  # nothing written: save again


@pytest.mark.rendering
def test_a_recovery_from_the_other_window_does_not_break_use_in_measure(qtbot, adjusted, qapp):
    import subprocess
    import sys

    from cloudet.register.solution_store import use_in_measure
    from cloudet.data.files import track_publications
    from cloudet.data.registration_files import covariance_path, load_registration, transforms_path

    w = adjusted
    rid = adjust_and_save(w, qtbot, "base")
    new_id = load_registration(w.project_state.view.root, rid)["adjustment_id"]
    seen = []

    def interleaved(src, dst):  # the old window reloads (recover_previous) between two steps of this one
        if dst.parent == transforms_path(w.project_state.view.root).parent and not seen:
            seen.append(1)
            code = ("import sys; from cloudet.register.results import recover_previous; "
                    f"recover_previous({str(w.project_state.view.root)!r})")
            subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ})

    with track_publications(interleaved):
        use_in_measure(w.project_state.view.root, rid)
    assert seen
    doc = load_registration(w.project_state.view.root)
    with np.load(covariance_path(w.project_state.view.root)) as z:
        assert str(z["adjustment_id"]) == doc["adjustment_id"] == new_id  # one whole solution: the run's
    assert (w.project_state.view.root / "registration" / "previous" / "transforms.json").is_file()


@pytest.mark.rendering
def test_the_solution_in_use_without_a_record_is_kept_before_it_leaves_measure(qtbot, adjusted, qapp):
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME
    from cloudet.register.solution_store import measure_solution, solution_doc, use_in_measure
    from cloudet.data.solutions import load_solutions
    from cloudet.data.registration_files import load_registration

    w = adjusted
    first = load_registration(w.project_state.view.root)["adjustment_id"]  # in use, no record
    s1 = adjust_and_save(w, qtbot, "one")
    w.register_panes.scans_tab.exclude(("a", "c"), "")
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    s2 = adjust_and_save(w, qtbot, "two")
    use_in_measure(w.project_state.view.root, s1)
    use_in_measure(w.project_state.view.root, s2)
    kept = [r for r in load_solutions(w.project_state.view.root) if r.extra.get("adjustment_id") == first]
    assert len(kept) == 1 and kept[0].extra["inputs_unknown"]  # the first one is still a solution
    w.register_panes.solutions_tab.refresh()
    assert w.register_panes.solutions_tab.items[kept[0].id].data(NAME, INPUTS_MARK) == "?"
    assert solution_doc(w.project_state.view.root, kept[0].id)["adjustment_id"] == first
    assert measure_solution(w.project_state.view.root) == s2
    use_in_measure(w.project_state.view.root, kept[0].id)  # and it can be used again
    assert load_registration(w.project_state.view.root)["adjustment_id"] == first


@pytest.mark.rendering
def test_a_name_that_fails_after_the_record_still_leaves_one_saved_solution(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.register import solution_store
    from cloudet.data.solutions import load_solutions
    from cloudet.gui.common.errors import UserError

    w = adjusted
    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)

    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(solution_store, "rename_solution", broken)
    from PySide6.QtWidgets import QDialog, QInputDialog

    w.dialogs.run = lambda dlg: (dlg.setTextValue("base") if isinstance(dlg, QInputDialog) else None) or QDialog.Accepted
    with pytest.raises(UserError, match="without a name"):
        w.files.save_solution()
    assert len(load_solutions(w.project_state.view.root)) == 1 and w.project_state.view.pending is None  # saved once: not to be saved again


@pytest.mark.rendering
def test_a_key_on_the_measure_radios_changes_nothing(qtbot, adjusted, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from cloudet.register.solution_store import measure_solution

    w = adjusted
    adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    before = measure_solution(w.project_state.view.root)
    rb = st.radios[before]
    rb.setFocus()
    QTest.keyClick(rb, Qt.Key_Down)
    QTest.keyClick(rb, Qt.Key_Up)
    assert measure_solution(w.project_state.view.root) == before and rb.focusPolicy() == Qt.NoFocus


@pytest.mark.rendering
def test_a_damaged_solution_keeps_the_file_warning_without_a_dialog(qtbot, adjusted, qapp):
    from PySide6.QtWidgets import QLabel, QMessageBox

    from cloudet.data.registration_files import transforms_path

    window = adjusted
    window.show()
    identity = adjust_and_save(window, qtbot, "damaged")
    path = transforms_path(window.project_state.view.root, identity)
    path.write_text("{")
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    solutions.tree.setCurrentItem(solutions.items[identity])

    assert any(label.isVisible() and path.name in label.text() for label in window.statusBar().findChildren(QLabel))
    assert not any(box.isVisible() for box in window.findChildren(QMessageBox))


@pytest.mark.rendering
def test_naming_the_solution_in_use_that_fails_halfway_shows_what_is_on_the_disk(qtbot, adjusted, qapp, monkeypatch):
    from cloudet.register import solution_store
    from cloudet.data.registration_files import ACTIVE_SOLUTION
    from cloudet.register.solution_store import measure_solution

    w = adjusted
    adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    assert ACTIVE_SOLUTION in st.items

    def broken(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(solution_store, "rename_solution", broken)
    w.actions.raise_errors = False
    st.items[ACTIVE_SOLUTION].setText(1, "first")
    w.actions.raise_errors = True
    kept = measure_solution(w.project_state.view.root)
    assert kept != ACTIVE_SOLUTION and ACTIVE_SOLUTION not in st.items and kept in st.items and st.radios[kept].isChecked()
