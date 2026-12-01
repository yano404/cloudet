"""Mark's writes of markers.json (Save, Export markers…) only over the cones its table was made from (newgui_2
part 4): the new window may save reference points meanwhile, and they must not be overwritten."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QDialog

from test_registration_run import _cones_project, _Harness, project, qapp  # noqa: F401 - fixtures


def _other_window_saves_a_cone(root):
    from cloudet.registration.markers import MarkerSet, Observation, load_markers, save_markers

    ms = load_markers(root)
    save_markers(root, MarkerSet(ms.observations + [Observation("b", "T7", (7.0, 7.0, 7.0))], sigma_mm=ms.sigma_mm))


def test_rows_entered_in_mark_are_not_written_over_cones_saved_meanwhile(qapp, project, tmp_path, monkeypatch):  # noqa: F811
    from cloudet.registration import Observation, load_markers
    from cloudet.ui.errors import UserError

    root, _ = _cones_project(project, tmp_path)
    win = _Harness(root)
    panel = win.scans_panel
    monkeypatch.setattr(panel, "_markers_confirm_manual", lambda e, w: not e)

    def enter(dlg):  # Enter markers…: the user adds T1 in a and b
        dlg.append_observations([Observation("a", "T1", (1, 2, 3)), Observation("b", "T1", (1, 2, 3))])
        dlg.save()
        return dlg.result()

    monkeypatch.setattr(panel, "_markers_run_dialog", enter)
    panel._markers_edit_manual()
    assert panel._mk_manual_pending is not None
    _other_window_saves_a_cone(root)  # the new window saves a cone meanwhile
    monkeypatch.setattr(panel, "_markers_run_dialog", lambda dlg: QDialog.Accepted)
    with pytest.raises(UserError, match="changed since Mark read them"):
        panel._markers_export()
    names = {o.marker for o in load_markers(root).observations}
    assert "T7" in names and "T1" not in names  # nothing written: the other window's cone kept
    assert panel._mk_manual_pending is None  # read again (the rows not written are said, to enter again)


def test_save_in_mark_writes_the_cones_of_the_file_and_refuses_after_a_change_meanwhile(qapp, project, tmp_path,  # noqa: F811
                                                                                     monkeypatch):
    from cloudet.registration import load_markers
    from cloudet.ui.errors import UserError

    root, _ = _cones_project(project, tmp_path)
    win = _Harness(root)
    panel = win.scans_panel
    panel._markers_write()  # nothing changed meanwhile: written (the same cones)
    rows, merged = panel._markers_table()
    _other_window_saves_a_cone(root)
    monkeypatch.setattr(panel, "_markers_table", lambda: (rows, merged))  # the table made before the change
    with pytest.raises(UserError, match="changed since"):
        panel._markers_write()
    assert "T7" in {o.marker for o in load_markers(root).observations}
