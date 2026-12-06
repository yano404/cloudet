"""The new window, stage 2 (newgui_2) part 1: the observations' inputs moved to the OBSERVATIONS table and the
Objects tree — the photogrammetry read as the CLI reads it, the probe values' σ, the table's three tabs."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_newgui import _fake_edges, _photo_project  # noqa: E402

VENDOR = ("Point Label,X,Y,Z,Sigma X,Sigma Y,Sigma Z\n"
          "ZBL1D11,133.324,140.803,-6606.566,0.222,0.099,0.157\n"
          "ZBL1D12,122.863,-134.503,-6606.598,0.398,0.184,0.267\n"
          "ZBL1D13,-0.887,-145.95,-6606.691,0.242,0.112,0.176\n"
          "ZBOXL11,10.0,20.0,-6000.0,0.2,0.2,0.2\n"
          "XYZ9,1.0,2.0,3.0,,,\n")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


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


def _accept(seen=None):
    from PySide6.QtWidgets import QDialog

    def run(dlg):
        if seen is not None:
            seen.append(dlg)
        return QDialog.Accepted
    return run


def test_selecting_multiple_polyworks_files_previews_mappings_then_saves(window, tmp_path):
    from cloudet.objects.references import load_references
    from cloudet.registration.markers import load_markers
    from cloudet.registration.scans import load_scans

    files = [tmp_path / name for name in ("markers_位置1.txt", "markers_位置 2 (3).txt", "markers_位置 15.txt")]
    for i, file in enumerate(files, 1):
        file.write_text(f"P{i}-T12,{i},2,3\n", encoding="utf-8")

    def confirm(dlg):
        assert dlg.table.cellWidget(0, 2).text() == "scan_1"
        assert dlg.table.cellWidget(2, 2).text() == "—"
        assert "位置 15 has no scan" in dlg.details.text()
        dlg.position_boxes[0].setEditText("arm west")
        dlg.position_boxes[1].setEditText("arm east")
        dlg.set_members(1, ())
        dlg.set_members(0, ("scan_2",))
        dlg.set_members(1, ("scan_1",))
        assert dlg.import_button.isEnabled()
        return 1

    window.ask_open_files = lambda *_args: list(map(str, files))
    window.run_dialog = confirm
    window.inputs.import_cones()
    scans = load_scans(window.project_root)
    assert scans.position_name(scans.get("scan_2").position_id) == "arm west"
    assert scans.position_name(scans.get("scan_1").position_id) == "arm east"
    observations = {scans.position_name(o.position_id): o for o in load_markers(window.project_root) if o.marker == "T12"}
    assert set(observations) == {"arm west", "arm east", "位置 15"}
    assert observations["arm west"].scan == "scan_2" and observations["arm west"].xyz == (1., 2., 3.)
    assert observations["arm east"].scan == "scan_1" and observations["arm east"].xyz == (2., 2., 3.)
    edits = [e for e in load_references(window.project_root).edits if e["op"] == "assign PolyWorks file"]
    assert [e["after"]["decided_by"] for e in edits] == ["edited", "edited", "default accepted"]
    assert all(e["at"] for e in edits)


    def reassign(dlg):
        dlg.position_boxes[0].setEditText("arm north")
        # Names on these files are only proposals, so choose both scans again.
        dlg.position_boxes[1].setEditText("arm east")
        dlg.set_members(0, ("scan_2",))
        dlg.set_members(1, ("scan_1",))
        return 1

    window.run_dialog = reassign
    window.inputs.import_cones()
    scans = load_scans(window.project_root)
    assert scans.position_name(scans.get("scan_2").position_id) == "arm north"
    assert {scans.position_name(o.position_id) for o in load_markers(window.project_root)
            if o.marker == "T12"} == {"arm north", "arm east", "位置 15"}


def test_the_window_reads_the_vendor_file_into_the_same_photogrammetry_json_as_the_cli(window, tmp_path_factory):
    from cloudet.cli import main
    from cloudet.registration.photogrammetry import photogrammetry_path

    w = window
    csv = tmp_path_factory.mktemp("in") / "photo_points.csv"
    csv.write_text(VENDOR, encoding="utf-8")
    seen = []
    w.run_dialog = _accept(seen)
    w.inputs.read_photogrammetry_file(csv)
    gui = photogrammetry_path(w.project_root).read_text(encoding="utf-8")
    assert "5 points (mm), 4 with their own sigma" in _text(seen[0])  # what was read is said first
    assert "XYZ9: not in the naming rule" in _text(seen[0])
    other = tmp_path_factory.mktemp("cli")
    _photo_project(other)
    assert main(["photogrammetry", str(other), "import", str(csv)]) == 0
    assert photogrammetry_path(other).read_text(encoding="utf-8") == gui  # the same file
    doc = json.loads(gui)
    assert [p["name"] for p in doc["points"]] == ["ZBL1D11", "ZBL1D12", "ZBL1D13", "ZBOXL11", "XYZ9"]
    assert doc["points"][0]["covariance"][0][0] == pytest.approx(0.222 ** 2)  # σ per axis kept
    # the table shows one row a point, those tied to no sticker too
    w.table.set_kind("photogrammetry")
    status = {w.table.table.item(i, 3).text().split(" ")[0]: w.table.table.item(i, 8).text()
              for i in range(w.table.table.rowCount())}
    assert set(status) == {"ZBL1D11", "ZBL1D12", "ZBL1D13", "ZBOXL11", "XYZ9"} and status["XYZ9"] == "no sticker"
    sig = {w.table.table.item(i, 3).text().split(" ")[0]: w.table.table.item(i, 5).text()
           for i in range(w.table.table.rowCount())}
    assert sig["ZBL1D11"] == "0.22/0.10/0.16 (file)" and sig["XYZ9"] == "0.2 (setting)"


def test_a_file_the_cli_refuses_is_refused_and_nothing_is_written(window, tmp_path_factory):
    from cloudet.registration.photogrammetry import photogrammetry_path
    from cloudet.ui.errors import UserError

    w = window
    before = photogrammetry_path(w.project_root).read_bytes()
    csv = tmp_path_factory.mktemp("in") / "twice.csv"
    csv.write_text(VENDOR + "ZBL1D11,1,2,3,0.1,0.1,0.1\n", encoding="utf-8")
    w.run_dialog = _accept()
    with pytest.raises(UserError, match="twice"):
        w.inputs.read_photogrammetry_file(csv)
    assert photogrammetry_path(w.project_root).read_bytes() == before


def test_the_import_notes_tell_the_names_outside_the_rule():
    from cloudet.objects.photo_table import import_notes, read_points_text

    pts = read_points_text(VENDOR)
    lines = import_notes(pts, units="mm", default_sigma_mm=0.2)
    assert lines[0].startswith("5 points (mm), 4 with their own sigma")
    assert any("XYZ9: not in the naming rule" in t for t in lines)


def test_a_probe_value_with_sigma_per_axis_is_an_error_on_its_row_only(window):
    from cloudet.objects.reference_points import load_reference_points

    w = window
    text = ("scan,marker,x,y,z,sx,sy,sz\n"
            "scan_1,T5,1,2,3,0.03,0.03,0.03\n"
            "scan_2,T5,1.1,2,3,0.02,0.05,0.03\n"
            "scan_2,T6,4,5,6,,,\n")
    seen = []
    w.run_dialog = _accept(seen)
    w.inputs.import_cones_text(text, "probe.csv")
    st = load_reference_points(w.project_root)
    got = {(o.scan, p.name) for p in st.references.points for o in p.observations}
    assert ("scan_1", "T5") in got and ("scan_2", "T6") in got  # the other rows saved
    assert ("scan_2", "T5") not in got  # the row with σ per axis not taken
    obs = {(o.scan, p.name): o for p in st.references.points for o in p.observations}
    assert obs[("scan_1", "T5")].covariance[0, 0] == pytest.approx(0.03 ** 2)  # one σ when the axes agree
    assert "1 rows not taken" in _text(seen[0])
    assert "σ differs per axis" in _text(seen[0])


def _text(dlg) -> str:
    from PySide6.QtWidgets import QLabel, QPlainTextEdit, QTextEdit

    out = [lb.text() for lb in dlg.findChildren(QLabel)]
    out += [t.toPlainText() for t in dlg.findChildren(QPlainTextEdit) + dlg.findChildren(QTextEdit)]
    return "\n".join(out)


def test_a_probe_value_without_sigma_is_told_not_counted_as_a_notice(tmp_path):
    from cloudet.objects.reference_points import check_rows

    rows = [{"scan": s, "id": "T1", "x": "1", "y": "2", "z": "3", "sigma": "", "use": "true", "class": "cone",
             "note": "", "source": "typed"} for s in ("scan_1", "scan_2")]
    _, checks = check_rows(rows, ["scan_1", "scan_2"], default_sigma_mm=0.03)
    assert [c.level for c in checks] == ["info", "info"]
    assert checks[0].text == "T1: σ: file default 0.03 mm"
    _, old = check_rows(rows, ["scan_1", "scan_2"])  # the old window's table: as before
    assert [c.level for c in old] == ["notice", "notice"]


def test_the_table_dialog_counts_no_notice_for_the_file_default(window):
    from cloudet.app2.table_dialog import TableDialog

    w = window
    dlg = TableDialog(w, w.inputs, "cones")
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "Probe values per scan"
    assert [dlg.tabs.tabText(i) for i in range(3)] == ["Photogrammetry", "Cone world coordinates",
                                                        "Probe values per scan"]
    assert dlg.notices["cones"] == []  # two rows without σ: told in the check column, not notices
    assert "σ: file default 0.03 mm" in dlg.cones.table.item(0, 10).text()
    assert "take the file's σ 0.03 mm" in dlg.summary.text()


def test_the_photogrammetry_table_keeps_what_was_not_changed_and_records_what_was(window):
    from cloudet.app2.table_dialog import TableDialog
    from cloudet.objects.photo_table import load_point_edits
    from cloudet.registration.photogrammetry import load_photogrammetry

    w = window
    before = load_photogrammetry(w.project_root)
    dlg = TableDialog(w, w.inputs, "photogrammetry")
    rows = dlg.photo.rows()
    name = rows[0]["name"]
    rows[0]["z"] = str(float(rows[0]["z"]) + 0.5)
    rows[0]["source"] = "typed"
    dlg.photo.set_rows(rows)
    dlg.recheck()
    dlg.save()
    after = load_photogrammetry(w.project_root)
    assert after.points[1:] == before.points[1:]  # untouched rows: the same points
    assert after.points[0].xyz[2] == pytest.approx(before.points[0].xyz[2] + 0.5)
    e = load_point_edits(w.project_root)
    assert len(e) == 1 and e[0]["target"] == name and e[0]["before"]["xyz"] == list(before.points[0].xyz)


def test_the_photogrammetry_table_does_not_overwrite_a_file_saved_meanwhile(window):
    from cloudet.app2.table_dialog import TableDialog
    from cloudet.registration.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
    from cloudet.ui.errors import UserError

    w = window
    dlg = TableDialog(w, w.inputs, "photogrammetry")
    rows = dlg.photo.rows()
    rows[0]["note"] = "checked"
    dlg.photo.set_rows(rows)
    save_photogrammetry(w.project_root, PhotoSet([PhotoPoint("ZX1", (0.0, 0.0, 0.0))]))  # the CLI, meanwhile
    with pytest.raises(UserError, match="changed since"):
        dlg.save()
    assert [p.name for p in load_photogrammetry(w.project_root).points] == ["ZX1"]


def test_a_photogrammetry_row_with_an_error_stops_the_save(window):
    from cloudet.app2.table_dialog import TableDialog
    from cloudet.ui.errors import UserError

    w = window
    dlg = TableDialog(w, w.inputs, "photogrammetry")
    rows = dlg.photo.rows()
    rows.append({"name": rows[0]["name"], "x": "1", "y": "2", "z": "abc", "sx": "", "sy": "", "sz": "",
                 "use": "true", "note": "", "source": "typed"})
    dlg.photo.set_rows(rows)
    dlg.recheck()
    assert dlg.errors["photogrammetry"] == 1 and "to fix" in dlg.save_btn.text()
    with pytest.raises(UserError, match="fix the rows"):
        dlg.save()


def test_faces_of_the_old_faces_json_are_marked_in_the_tree():
    from types import SimpleNamespace

    from cloudet.objects.model import Face, Objects
    from cloudet.objects.tree import objects_tree

    f = Face("slope", "slope", made={"by": "faces.json"})
    view = SimpleNamespace(objects=Objects(unassigned=[f]), mark_sources={}, notes=[])
    top, _ = objects_tree(view)
    node = top[-1].children[0]
    assert node.flag == "faces.json" and "[faces.json]" in node.label and node.label.startswith("slope")


def test_from_the_vendor_file_to_the_objects_in_the_new_window_alone(window, tmp_path_factory):
    from cloudet.app2.name_rules_dialog import NameRulesDialog
    from cloudet.objects.model import load_objects
    from cloudet.objects.names import example_name_rules
    from cloudet.project.store import CloudetSettings, save_settings

    w = window
    csv = tmp_path_factory.mktemp("in") / "photo_points.csv"
    csv.write_text(VENDOR, encoding="utf-8")
    w.run_dialog = _accept()
    w.inputs.read_photogrammetry_file(csv)
    save_settings(w.project_root, CloudetSettings(name_rules=example_name_rules()))
    w.tabs.setCurrentWidget(w.objects_tab.page)
    rows = []
    def apply(dlg):
        assert isinstance(dlg, NameRulesDialog)
        rows.append(dlg.preview_table.rowCount())
        dlg.accept()
        return dlg.result()

    w.run_dialog = apply
    w.objects_tab.create()
    objs = load_objects(w.project_root)
    assert rows and objs is not None
    assert {o.id for o in objs.objects} >= {"B1", "BOX"}  # made from the names just read
    assert "ZBL1D11" in {n for o in objs.objects for f in o.faces for n in f.photo}


def test_use_is_a_check_box_on_the_left_and_pasting_rows_without_a_header_reads_as_before(window):
    from PySide6.QtCore import Qt

    from cloudet.app2.table_dialog import TableDialog
    from cloudet.objects.reference_points import parse_rows

    w = window
    dlg = TableDialog(w, w.inputs, "cones")
    t = dlg.cones.table
    assert t.horizontalHeaderItem(0).text() == "use" and dlg.photo.table.horizontalHeaderItem(0).text() == "use"
    assert dlg.world_table.horizontalHeaderItem(0).text() == "use"
    text = "scan_1\tT9\t1.5\t2.5\t3.5\t0.04\tfalse\tcone\tby hand\nscan_2\tT9\t1.6\t2.5\t3.5\t\ttrue\tcone\t"
    before, _ = parse_rows(text, source="pasted")  # the order of rows without a header: unchanged
    n0 = t.rowCount()
    dlg.add_text("cones", text, source="pasted")
    got = dlg.cones.rows()[n0:]
    keys = ("scan", "id", "x", "y", "z", "sigma", "use", "class", "note")
    assert [{k: r[k] for k in keys} for r in got] == [{k: r[k] for k in keys} for r in before]
    assert t.item(n0, 0).checkState() == Qt.Unchecked and t.item(n0 + 1, 0).checkState() == Qt.Checked
    assert t.item(n0, 1).text() == "scan_1" and t.item(n0, 2).text() == "T9"
    t.item(n0, 0).setCheckState(Qt.Checked)  # ticked by hand: the row reads use true, marked typed
    r = dlg.cones.rows()[n0]
    assert r["use"] == "true" and r["source"].startswith("typed")
