"""Dialog for hand-entered markers: rows, paste, result, save."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QDialog  # noqa: E402

from cloudet.registration.markers import Observation  # noqa: E402
from cloudet.ui.markers_dialog import (  # noqa: E402
    _CLASS, _MARKER, _SCAN, _USE, _X, _Y, _Z, COLUMNS, ManualMarkersDialog,
)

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
    d.table.item(2, _X).setText("7")  # an edited row keeps them too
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
    for j, text in zip((_SCAN, _MARKER, _X, _Y, _Z), ("scan_1", "T1", "1", "x", "3")):
        d.table.item(0, j).setText(text)
    with pytest.raises(ValueError, match="row 1"):
        d.observations()
    d.table.item(0, _Y).setText("2")
    d.table.item(0, _USE).setCheckState(Qt.Unchecked)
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


def test_use_is_a_check_box_on_the_left():
    d = _dialog([Observation("scan_1", "T1", (0, 0, 0), use=False)])
    assert COLUMNS[0] == "Use" and _USE == 0
    item = d.table.item(0, _USE)
    assert item.text() == "" and item.checkState() == Qt.Unchecked
    assert item.flags() & Qt.ItemIsUserCheckable and not item.flags() & Qt.ItemIsEditable


def test_scan_and_class_are_picked_from_lists():
    d = _dialog([Observation("scan_2", "T1", (0, 0, 0), kind="probe")])
    d.add_row()  # a new row: scan as above, class cone; empty, so skipped
    assert d.table.item(1, _SCAN).text() == "scan_2" and d.table.item(1, _CLASS).text() == "cone"
    assert len(d.observations()) == 1

    scan = d.table.itemDelegateForColumn(_SCAN)
    box = scan.createEditor(d.table.viewport(), None, d.table.model().index(1, _SCAN))
    assert [box.itemText(i) for i in range(box.count())] == ["scan_1", "scan_2"] and not box.isEditable()
    box.setCurrentIndex(0)
    scan.setModelData(box, d.table.model(), d.table.model().index(1, _SCAN))
    assert d.table.item(1, _SCAN).text() == "scan_1"

    d.table.setCurrentCell(1, _SCAN)  # picking from the open list commits at once
    d.table.editItem(d.table.item(1, _SCAN))
    box = d.table.cellWidget(1, _SCAN) or d.table.findChild(QComboBox)
    box.setCurrentIndex(1)
    box.activated.emit(1)
    assert d.table.item(1, _SCAN).text() == "scan_2"

    cls = d.table.itemDelegateForColumn(_CLASS)
    box = cls.createEditor(d.table.viewport(), None, d.table.model().index(1, _CLASS))
    assert [box.itemText(i) for i in range(box.count())] == ["cone", "probe"] and box.isEditable()


def test_a_scan_the_project_does_not_have_shows_in_red():
    d = _dialog()
    d.paste_text("scan_9,T1,1,2,3\nscan_1,T1,1,2,3\n")
    assert d.table.item(0, _SCAN).foreground().color().name() == "#b00020"
    assert d.table.item(0, _SCAN).toolTip() == "not a scan of this project"
    assert d.table.item(1, _SCAN).toolTip() == ""
    d.table.item(0, _SCAN).setText("scan_2")
    assert d.table.item(0, _SCAN).toolTip() == ""
    d.paste_text("scan_9,T2,1,2,3\n")
    d.add_row()  # an unknown scan is not carried into a new row
    assert d.table.item(3, _SCAN).text() == ""


def _button(d, text):
    from PySide6.QtWidgets import QPushButton

    (b,) = [b for b in d.findChildren(QPushButton) if b.text() == text]
    return b


def test_the_buttons_work_when_clicked():
    """clicked passes checked=False: every button must still do its job."""
    d = _dialog([Observation("scan_1", "T1", (0, 0, 0))])
    _button(d, "Add row").click()
    assert d.table.rowCount() == 2 and d.table.item(1, _SCAN).text() == "scan_1"
    assert d.error_label.text() == ""
    d.table.selectRow(1)
    _button(d, "Delete rows").click()
    assert d.table.rowCount() == 1
    QApplication.clipboard().setText("scan_2,T2,1,2,3\n")
    _button(d, "Paste").click()
    assert d.table.rowCount() == 2 and d.table.item(1, _MARKER).text() == "T2"
    _button(d, "Save").click()
    assert d.result() == QDialog.Accepted


def test_an_error_in_a_button_is_shown_not_swallowed(monkeypatch, ui_errors):
    d = _dialog()
    monkeypatch.setattr(QApplication, "clipboard", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    _button(d, "Paste").click()
    assert d.error_label.text() == "error: boom"
    ui_errors.expect("markers dialog", RuntimeError)  # a bug: reported, so a test sees it
