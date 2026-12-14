from __future__ import annotations

import os
import numpy as np
import pytest

pytest.importorskip("open3d")

from PySide6.QtCore import Qt

from tests.support.window_actions import wait_for_result
from tests.support.adjustment_window_testbed import adjust_and_save, adjusted, project, qapp, walls


@pytest.fixture
def editable_solution_list(qtbot, adjusted, qapp):
    window = adjusted
    adjust_and_save(window, qtbot, "base")
    other = adjust_and_save(window, qtbot, "other")
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    return window, solutions, other


def _rename_row(solutions, identity, name):
    index = solutions.solution_index(identity, 1)
    index.model().setData(index, name)


@pytest.mark.rendering
def test_editing_solution_cell_saves_name(editable_solution_list):
    from cloudet.data.solution_catalogue import solution_names

    window, solutions, other = editable_solution_list
    _rename_row(solutions, other, "second")
    assert solution_names(window.project_state.view.root)[other] == "second"


@pytest.mark.rendering
def test_editing_to_taken_name_restores_cell(editable_solution_list):
    from cloudet.data.solution_catalogue import solution_names

    window, solutions, other = editable_solution_list
    _rename_row(solutions, other, "second")
    window.actions.raise_errors = False
    try:
        _rename_row(solutions, other, "base")
    finally:
        window.actions.raise_errors = True
    assert any("another solution is called 'base'" in error for error in window.actions.errors)
    assert solution_names(window.project_state.view.root)[other] == "second"
    assert solutions.solution_index(other, 1).data() == "second"


@pytest.mark.rendering
def test_renaming_active_keeps_it_in_use(editable_solution_list):
    """Naming current solution keeps it in use."""
    from cloudet.data.registration_files import ACTIVE_SOLUTION
    from cloudet.data.solution_catalogue import measure_solution, solution_names

    window, solutions, _ = editable_solution_list
    assert ACTIVE_SOLUTION in solutions.solution_ids
    _rename_row(solutions, ACTIVE_SOLUTION, "first")
    root = window.project_state.view.root
    name = next(key for key, value in solution_names(root).items() if value == "first")
    assert measure_solution(root) == name
    assert ACTIVE_SOLUTION not in solutions.solution_ids and solutions.radios[name].isChecked()


def accepted_dialog_result():
    from PySide6.QtWidgets import QDialog

    return QDialog.Accepted


@pytest.mark.rendering
def test_changed_inputs_are_flagged(qtbot, adjusted, qapp):
    """A run whose inputs changed is marked."""
    w = adjusted
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME
    from cloudet.data.markers import MarkerSet, Observation, save_markers

    rid = adjust_and_save(w, qtbot, "base")
    w.register_panes.scans_tab.exclude(("b", "c"), "for the next trial")  # the run records its own overlaps left out: not stale
    w.register_panes.summary.boxes["hold_sticker_normal"].setChecked(True)  # nor the next Adjust's settings
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    assert w.register_panes.solutions_tab.solution_index(rid, NAME).data(INPUTS_MARK) == ""
    save_markers(w.project_state.view.root, MarkerSet([Observation("a", "T1", (1.0, 2.0, 3.0))], sigma_mm=0.03))
    w.register_panes.solutions_tab.refresh()
    assert w.register_panes.solutions_tab.solution_index(rid, NAME).data(INPUTS_MARK) == "⚠"
    assert "Inputs changed" in w.register_panes.solutions_tab.solution_index(rid, NAME).data(Qt.ToolTipRole)


@pytest.mark.rendering
@pytest.mark.parametrize("damage", ["missing", "incomplete", "wrong adjustment"])
def test_incomplete_solution_cannot_be_used(qtbot, adjusted, qapp, damage):
    """Refusing a damaged solution leaves the catalogue and current pose intact."""
    from cloudet.register.solution_commands import use_in_measure
    from cloudet.data.registration_files import covariance_path, registration_dir

    root = adjusted.project_state.view.root
    identity = adjust_and_save(adjusted, qtbot, "base")
    covariance = covariance_path(root, identity)
    if damage == "missing":
        covariance.unlink()
    else:
        with np.load(covariance) as archive:
            adjustment_id = archive["adjustment_id"]
        np.savez(covariance, adjustment_id=adjustment_id if damage == "incomplete" else "different")

    def saved_files():
        return {path: path.read_bytes() for path in registration_dir(root).rglob("*") if path.is_file()}

    before = saved_files()
    with pytest.raises((OSError, ValueError)):
        use_in_measure(root, identity)
    assert saved_files() == before


@pytest.mark.rendering
def test_interrupted_switch_keeps_whole_fit(qtbot, adjusted, qapp):
    """Use in measure cut short leaves one whole solution in use."""
    from cloudet.register.solution_commands import use_in_measure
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
def test_duplicate_name_prevents_save(qtbot, adjusted, qapp):
    """A name taken is refused before the solution is written."""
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
def test_other_window_recovery_keeps_active(qtbot, adjusted, qapp):
    """A recovery from the other window does not break use in measure."""
    import subprocess
    import sys

    from cloudet.register.solution_commands import use_in_measure
    from cloudet.data.files import track_publications
    from cloudet.data.registration_files import covariance_path, load_registration, transforms_path

    w = adjusted
    rid = adjust_and_save(w, qtbot, "base")
    new_id = load_registration(w.project_state.view.root, rid)["adjustment_id"]
    seen = []

    def interleaved(src, dst):  # another reader reloads between two publication steps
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
def test_switch_preserves_unrecorded_fit(qtbot, adjusted, qapp):
    """The solution in use without a record is kept before it leaves measure."""
    from cloudet.gui.register.solutions import INPUTS_MARK, NAME
    from cloudet.data.solution_catalogue import measure_solution, solution_doc
    from cloudet.register.solution_commands import use_in_measure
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
    assert w.register_panes.solutions_tab.solution_index(kept[0].id, NAME).data(INPUTS_MARK) == "?"
    assert solution_doc(w.project_state.view.root, kept[0].id)["adjustment_id"] == first
    assert measure_solution(w.project_state.view.root) == s2
    use_in_measure(w.project_state.view.root, kept[0].id)  # and it can be used again
    assert load_registration(w.project_state.view.root)["adjustment_id"] == first


@pytest.mark.rendering
def test_failed_name_keeps_saved_result(qtbot, adjusted, qapp, monkeypatch):
    """A name that fails after the record still leaves one saved solution."""
    from cloudet.data import solution_catalogue
    from cloudet.data.solutions import load_solutions
    from cloudet.gui.common.errors import UserError

    w = adjusted
    w.register_panes.summary.buttons["Adjust"].click()
    wait_for_result(qtbot, lambda: not w.job_queue.active, timeout=60_000)

    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(solution_catalogue, "rename_solution", broken)
    from PySide6.QtWidgets import QDialog, QInputDialog

    w.dialogs.run = lambda dlg: (dlg.setTextValue("base") if isinstance(dlg, QInputDialog) else None) or QDialog.Accepted
    with pytest.raises(UserError, match="without a name"):
        w.files.save_solution()
    assert len(load_solutions(w.project_state.view.root)) == 1 and w.project_state.view.pending is None  # saved once: not to be saved again


@pytest.mark.rendering
def test_keyboard_does_not_switch_measure(qtbot, adjusted, qapp):
    """A key on the measure radios changes nothing."""
    from PySide6.QtTest import QTest

    from cloudet.data.solution_catalogue import measure_solution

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
def test_damaged_solution_warns_inline(qtbot, adjusted, qapp):
    """A damaged solution keeps the file warning without a dialog."""
    from PySide6.QtWidgets import QLabel, QMessageBox

    from cloudet.data.registration_files import transforms_path

    window = adjusted
    window.show()
    identity = adjust_and_save(window, qtbot, "damaged")
    path = transforms_path(window.project_state.view.root, identity)
    path.write_text("{")
    solutions = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(solutions.page)
    solutions.tree.setCurrentIndex(solutions.solution_index(identity))

    assert any(label.isVisible() and path.name in label.text() for label in window.statusBar().findChildren(QLabel))
    assert not any(box.isVisible() for box in window.findChildren(QMessageBox))


@pytest.mark.rendering
def test_partial_rename_shows_disk_state(qtbot, adjusted, qapp, monkeypatch):
    """Naming the solution in use that fails halfway shows what is on the disk."""
    from cloudet.data import solution_catalogue
    from cloudet.data.registration_files import ACTIVE_SOLUTION
    from cloudet.data.solution_catalogue import measure_solution

    w = adjusted
    adjust_and_save(w, qtbot, "base")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.solutions_tab.page)
    st = w.register_panes.solutions_tab
    assert ACTIVE_SOLUTION in st.solution_ids

    def broken(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(solution_catalogue, "rename_solution", broken)
    w.actions.raise_errors = False
    name = st.solution_index(ACTIVE_SOLUTION, 1)
    name.model().setData(name, "first")
    w.actions.raise_errors = True
    kept = measure_solution(w.project_state.view.root)
    assert kept != ACTIVE_SOLUTION and ACTIVE_SOLUTION not in st.solution_ids and kept in st.solution_ids and st.radios[kept].isChecked()
