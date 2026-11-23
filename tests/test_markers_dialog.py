"""Dialog for hand-entered markers: rows, paste, result, save."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from cloudet.registration.markers import Observation  # noqa: E402
from cloudet.ui.markers_dialog import ManualMarkersDialog  # noqa: E402

APP = QApplication.instance() or QApplication([])


def _dialog(obs=(), on_save=lambda o: True):
    return ManualMarkersDialog(None, ["scan_1", "scan_2"], list(obs), on_save)


def test_existing_rows_come_back_unchanged():
    obs = [Observation("scan_1", "T1", (-1107.102, 102.288, 76.871), sigma_mm=0.03, note="n"),
           Observation("scan_2", "T1", (1.0, 2.0, 3.0), use=False, kind="probe")]
    obs.append(Observation("scan_1", "T2", (4.0, 5.0, 6.0), kind="probe", normal=(0.0, 0.0, 1.0),
                           offset_mm=0.5, fit_sigma_mm=0.01))  # fields the table does not show
    d = _dialog(obs)
    assert d.observations() == obs
    d.table.item(2, 2).setText("7")  # an edited row keeps them too
    assert d.observations()[2] == Observation("scan_1", "T2", (7.0, 5.0, 6.0), kind="probe",
                                              normal=(0.0, 0.0, 1.0), offset_mm=0.5, fit_sigma_mm=0.01)


def test_paste_appends_spreadsheet_rows_and_empty_rows_are_skipped():
    d = _dialog([Observation("scan_1", "T1", (0, 0, 0))])
    d.add_row()  # left empty
    d.paste_text("scan\tmarker\tx\ty\tz\nscan_2\tT1\t1\t2\t3\nscan_2\tT2\t4\t5\t6\n")
    assert [(o.scan, o.marker, o.xyz) for o in d.observations()] == [
        ("scan_1", "T1", (0.0, 0.0, 0.0)), ("scan_2", "T1", (1.0, 2.0, 3.0)), ("scan_2", "T2", (4.0, 5.0, 6.0))]
    d.paste_text("scan_2,T3,1,2")  # a bad row: nothing appended, the error is shown
    assert len(d.observations()) == 3 and d.error_label.text().startswith("Paste:")


def test_a_bad_cell_names_its_row_and_unchecked_use_is_kept():
    d = _dialog()
    d.add_row()
    for j, text in enumerate(("scan_1", "T1", "1", "x", "3")):
        d.table.item(0, j).setText(text)
    with pytest.raises(ValueError, match="row 1"):
        d.observations()
    d.table.item(0, 3).setText("2")
    d.table.item(0, 5).setCheckState(Qt.Unchecked)
    (o,) = d.observations()
    assert o.xyz == (1.0, 2.0, 3.0) and not o.use and o.kind == "cone"


def test_save_closes_only_when_the_caller_saved():
    seen = []
    d = _dialog([Observation("scan_1", "T1", (0, 0, 0))], on_save=lambda o: seen.append(o) or False)
    d.save()
    assert seen and d.result() != QDialog.Accepted
    d = _dialog([Observation("scan_1", "T1", (0, 0, 0))], on_save=lambda o: True)
    d.save()
    assert d.result() == QDialog.Accepted


def test_a_failing_save_is_shown_and_keeps_the_dialog_open():
    def fail(_):
        raise OSError("disk full")

    d = _dialog([Observation("scan_1", "T1", (0, 0, 0))], on_save=fail)
    d.save()
    assert d.error_label.text() == "Not saved: disk full" and d.result() != QDialog.Accepted


def test_pasted_use_sigma_note_class_are_kept():
    d = _dialog()
    d.paste_text("scan_1\tT1\t1\t2\t3\tno\t0.02\tnot seated\tprobe\n")
    (o,) = d.observations()
    assert (o.use, o.sigma_mm, o.note, o.kind) == (False, 0.02, "not seated", "probe")
