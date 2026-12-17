"""Edit Register inputs through the Observations controls and dialogs."""

from __future__ import annotations

from hashlib import sha256
import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QInputDialog, QLabel, QMessageBox, QPlainTextEdit, QTextEdit

from cloudet.cli import main
from cloudet.data.markers import load_markers
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.photo_edits import load_point_edits
from cloudet.data.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    load_photogrammetry,
    photogrammetry_path,
    save_photogrammetry,
)
from cloudet.data.references import load_references
from cloudet.data.scans import load_scans
from cloudet.data.settings import CloudetSettings, save_settings
from cloudet.gui.common.errors import UserError
from cloudet.gui.register.table_dialog import TableDialog
from cloudet.register.reference_points import load_reference_points, parse_rows, validate_cone_rows
from tests.support.photo_testbed import make_photo_window, open_inputs, qapp, window, write_photo_project  # noqa: E402,F401
from tests.support.project_records import sample_name_rules
from tests.support.window_actions import wait_for_result

VENDOR = ("Point Label,X,Y,Z,Sigma X,Sigma Y,Sigma Z\n"
          "ZBL1D11,133.324,140.803,-6606.566,0.222,0.099,0.157\n"
          "ZBL1D12,122.863,-134.503,-6606.598,0.398,0.184,0.267\n"
          "ZBL1D13,-0.887,-145.95,-6606.691,0.242,0.112,0.176\n"
          "ZBOXL11,10.0,20.0,-6000.0,0.2,0.2,0.2\n"
          "XYZ9,1.0,2.0,3.0,,,\n")


def _accept(seen=None):

    def run(dlg):
        if seen is not None:
            seen.append(dlg)
        return QDialog.Accepted
    return run


@pytest.mark.rendering
def test_multi_file_import_previews_mapping(window, tmp_path):
    """Selecting multiple polyworks files previews mappings then saves."""

    files = [tmp_path / name for name in ("markers_位置1.txt", "markers_位置 2 (3).txt", "markers_位置 15.txt")]
    for i, file in enumerate(files, 1):
        file.write_text(f"P{i}-T12,{i},2,3\n", encoding="utf-8")

    def confirm(dlg):
        assert dlg.table.indexWidget(dlg.table.index_for_row(0, 2)).findChild(QLabel).text() == "scan_1"
        assert dlg.table.indexWidget(dlg.table.index_for_row(2, 2)).findChild(QLabel).text() == "—"
        assert "位置 15 has no scan" in dlg.details.text()
        dlg.position_boxes[0].setEditText("arm west")
        dlg.position_boxes[1].setEditText("arm east")
        dlg.set_members(1, ())
        dlg.set_members(0, ("scan_2",))
        dlg.set_members(1, ("scan_1",))
        assert dlg.import_button.isEnabled()
        return 1

    window.dialogs.open_files = lambda *_args: list(map(str, files))
    window.dialogs.run = confirm
    window.register_panes.inputs.import_cones()
    scans = load_scans(window.project_state.view.root)
    assert scans.position_name(scans.get("scan_2").position_id) == "arm west"
    assert scans.position_name(scans.get("scan_1").position_id) == "arm east"
    observations = {scans.position_name(o.position_id): o for o in load_markers(window.project_state.view.root) if o.marker == "T12"}
    assert set(observations) == {"arm west", "arm east", "位置 15"}
    assert observations["arm west"].scan == "scan_2" and observations["arm west"].xyz == (1., 2., 3.)
    assert observations["arm east"].scan == "scan_1" and observations["arm east"].xyz == (2., 2., 3.)
    edits = [e for e in load_references(window.project_state.view.root).edits if e["op"] == "assign PolyWorks file"]
    assert [e["after"]["decided_by"] for e in edits] == ["edited", "edited", "default accepted"]
    assert all(e["at"] for e in edits)


    def reassign(dlg):
        dlg.position_boxes[0].setEditText("arm north")
        # Names on these files are only proposals, so choose both scans again.
        dlg.position_boxes[1].setEditText("arm east")
        dlg.set_members(0, ("scan_2",))
        dlg.set_members(1, ("scan_1",))
        return 1

    window.dialogs.run = reassign
    window.register_panes.inputs.import_cones()
    scans = load_scans(window.project_state.view.root)
    assert scans.position_name(scans.get("scan_2").position_id) == "arm north"
    assert {scans.position_name(o.position_id) for o in load_markers(window.project_state.view.root)
            if o.marker == "T12"} == {"arm north", "arm east", "位置 15"}


@pytest.mark.rendering
def test_edit_menu_undoes_probe_import(window, tmp_path, qtbot):
    export = tmp_path / "markers_位置 1.txt"
    export.write_text("P1-T97,1,2,3\n", encoding="utf-8")
    window.dialogs.open_files = lambda *_args: [str(export)]
    window.dialogs.run = _accept()
    window.guard(window.register_panes.inputs.import_cones, workspace="register")
    root = window.project_state.view.root
    assert any(row.marker == "T97" for row in load_markers(root))

    action = window.edit_history.action
    assert action.isEnabled() and action.text() == "Undo Import cone files"
    action.trigger()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert all(row.marker != "T97" for row in load_markers(root))


@pytest.mark.rendering
def test_edit_menu_undoes_reference_csv(window, qtbot):
    window.dialogs.run = _accept()
    controller = window.register_panes.inputs
    window.guard(lambda: controller.import_cones_text("scan,id,x,y,z\nscan_1,T98,1,2,3\n", "probes.csv"),
                 workspace="register")
    root = window.project_state.view.root
    assert any(row.marker == "T98" for row in load_markers(root))

    action = window.edit_history.action
    assert action.isEnabled() and action.text() == "Undo Import reference points"
    action.trigger()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert all(row.marker != "T98" for row in load_markers(root))


@pytest.mark.rendering
def test_vendor_import_matches_cli(window, tmp_path_factory):
    """The window reads the vendor file into the same photogrammetry json as the cli."""

    w = window
    csv = tmp_path_factory.mktemp("in") / "marker_points.csv"
    csv.write_text(VENDOR, encoding="utf-8")
    seen = []
    w.dialogs.run = _accept(seen)
    w.register_panes.inputs.read_photogrammetry_file(csv)
    gui = json.loads(photogrammetry_path(w.project_state.view.root).read_bytes())
    assert "5 points (mm), 4 with their own sigma" in _text(seen[0])  # what was read is said first
    other = tmp_path_factory.mktemp("cli")
    write_photo_project(other)
    assert main(["photogrammetry", str(other), "import", str(csv)]) == 0
    cli = json.loads(photogrammetry_path(other).read_bytes())
    for key in ("format", "version", "units", "body"):
        assert cli[key] == gui[key]
    assert gui["inputs"][0]["digest"] == cli["inputs"][0]["digest"] == sha256(csv.read_bytes()).hexdigest()
    doc = gui["body"]
    assert [p["name"] for p in doc["points"]] == ["ZBL1D11", "ZBL1D12", "ZBL1D13", "ZBOXL11", "XYZ9"]
    assert doc["points"][0]["covariance_mm2"][0][0] == pytest.approx(0.222 ** 2)  # σ per axis kept
    # the table shows one row a point, those tied to no sticker too
    w.register_panes.table.set_kind("photogrammetry")
    model = w.register_panes.table.table.model()
    rows = [(model.index(row, 3).data().split()[0], model.index(row, 5).data(),
             model.index(row, w.register_panes.table.STATUS).data()) for row in range(model.rowCount())]
    status = {name: status for name, _, status in rows}
    assert set(status) == {"ZBL1D11", "ZBL1D12", "ZBL1D13", "ZBOXL11", "XYZ9"} and status["XYZ9"] == "no sticker"
    sig = {name: sigma for name, sigma, _ in rows}
    assert sig["ZBL1D11"] == "0.22/0.10/0.16 (file)" and sig["XYZ9"] == "0.2 (setting)"


@pytest.fixture
def duplicate_photo_file(window, tmp_path_factory):
    source = tmp_path_factory.mktemp("in") / "twice.csv"
    source.write_text(VENDOR + "ZBL1D11,1,2,3,0.1,0.1,0.1\n", encoding="utf-8")
    window.dialogs.run = _accept()
    return source


@pytest.mark.rendering
def test_a_duplicate_photo_name_is_refused(window, duplicate_photo_file):

    with pytest.raises(UserError, match="twice"):
        window.register_panes.inputs.read_photogrammetry_file(duplicate_photo_file)


@pytest.mark.rendering
def test_refused_photo_import_keeps_record(window, duplicate_photo_file):
    """A refused photo import leaves the record untouched."""

    record = photogrammetry_path(window.project_state.view.root)
    before = record.read_bytes()
    with pytest.raises(UserError):
        window.register_panes.inputs.read_photogrammetry_file(duplicate_photo_file)
    assert record.read_bytes() == before


@pytest.mark.rendering
def test_read_rejects_header_without_points(window, tmp_path, monkeypatch):
    """Read file rejects a header without points."""

    source = tmp_path / "empty.csv"
    source.write_text("name,x,y,z\n")
    target = photogrammetry_path(window.project_state.view.root)
    before = target.read_bytes()
    dialogs = []
    window.dialogs.run = _accept(dialogs)
    window.actions.raise_errors = False
    monkeypatch.setattr(window.dialogs, "open_file", lambda *_args: str(source))

    table = window.register_panes.table
    table.filter_buttons["photogrammetry"].click()
    table.input_buttons["Read file…"][0].click()

    warning, = window.findChildren(QMessageBox)
    assert "no photogrammetry points" in warning.text()
    warning.close()
    assert dialogs == []
    assert target.read_bytes() == before


@pytest.mark.rendering
@pytest.mark.parametrize("text", ["", "name,x,y,z\n"])
def test_paste_rejects_empty_points(window, text):
    """Paste rejects a table without points."""

    dialog = TableDialog(window, window.register_panes.inputs, "photogrammetry")
    before = dialog.photo.rows()
    with pytest.raises(ValueError, match="no photogrammetry points"):
        dialog.add_text("photogrammetry", text, source="pasted")
    assert dialog.photo.rows() == before
    dialog.close()


@pytest.mark.rendering
def test_anisotropic_sigma_flags_one_row(window):
    """A probe value with sigma per axis is an error on its row only."""

    w = window
    text = ("scan,marker,x,y,z,sx,sy,sz\n"
            "scan_1,T5,1,2,3,0.03,0.03,0.03\n"
            "scan_2,T5,1.1,2,3,0.02,0.05,0.03\n"
            "scan_2,T6,4,5,6,,,\n")
    seen = []
    w.dialogs.run = _accept(seen)
    w.register_panes.inputs.import_cones_text(text, "probe.csv")
    st = load_reference_points(w.project_state.view.root)
    got = {(o.scan, p.name) for p in st.references.points for o in p.observations}
    assert ("scan_1", "T5") in got and ("scan_2", "T6") in got  # the other rows saved
    assert ("scan_2", "T5") not in got  # the row with σ per axis not taken
    obs = {(o.scan, p.name): o for p in st.references.points for o in p.observations}
    assert obs[("scan_1", "T5")].covariance[0, 0] == pytest.approx(0.03 ** 2)  # one σ when the axes agree
    assert "1 rows not taken" in _text(seen[0])
    assert "σ differs per axis" in _text(seen[0])


def _text(dlg) -> str:

    out = [lb.text() for lb in dlg.findChildren(QLabel)]
    out += [t.toPlainText() for t in dlg.findChildren(QPlainTextEdit) + dlg.findChildren(QTextEdit)]
    return "\n".join(out)


def test_missing_sigma_is_not_a_notice(tmp_path):
    """A probe value without sigma is told not counted as a notice."""

    rows = [{"scan": s, "id": "T1", "x": "1", "y": "2", "z": "3", "sigma": "", "use": "true", "class": "cone",
             "note": "", "source": "typed"} for s in ("scan_1", "scan_2")]
    _, checks = validate_cone_rows(rows, ["scan_1", "scan_2"], default_sigma_mm=0.03)
    assert [c.level for c in checks] == ["info", "info"]
    assert checks[0].text == "T1: σ: file default 0.03 mm"
    _, old = validate_cone_rows(rows, ["scan_1", "scan_2"])  # loaded from saved observations
    assert [c.level for c in old] == ["notice", "notice"]


@pytest.mark.rendering
def test_default_sigma_is_not_a_notice(window):
    """The table dialog counts no notice for the file default."""

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "cones")
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "Probe values per scan"
    assert [dlg.tabs.tabText(i) for i in range(3)] == ["Photogrammetry", "Cone world coordinates",
                                                        "Probe values per scan"]
    assert dlg.notices["cones"] == []  # two rows without σ: told in the check column, not notices
    assert "σ: file default 0.03 mm" in dlg.cones.table.model().index(0, 10).data()
    assert "take the file's σ 0.03 mm" in dlg.summary.text()


@pytest.fixture
def edited_photo_table(window):

    w = window
    before = load_photogrammetry(w.project_state.view.root)
    dlg = TableDialog(w, w.register_panes.inputs, "photogrammetry")
    rows = dlg.photo.rows()
    name = rows[0]["name"]
    rows[0]["z"] = str(float(rows[0]["z"]) + 0.5)
    rows[0]["source"] = "typed"
    dlg.photo.set_rows(rows)
    dlg.recheck()
    dlg.save()
    after = load_photogrammetry(w.project_state.view.root)
    edits = load_point_edits(w.project_state.view.root)
    return before, after, name, edits


@pytest.mark.rendering
def test_photo_edit_keeps_other_rows(edited_photo_table):
    """Saved photo edit preserves the other rows."""
    before, after, _, _ = edited_photo_table
    assert after.points[1:] == before.points[1:]


@pytest.mark.rendering
def test_photo_edit_updates_coordinate(edited_photo_table):
    """Saved photo edit updates the coordinate."""
    before, after, _, _ = edited_photo_table
    assert after.points[0].xyz[2] == pytest.approx(before.points[0].xyz[2] + 0.5)


@pytest.mark.rendering
def test_photo_edit_records_previous_point(edited_photo_table):
    """Saved photo edit records the previous coordinate."""
    before, _, name, edits = edited_photo_table
    assert len(edits) == 1
    assert edits[0]["target"] == name
    assert edits[0]["before"]["xyz"] == list(before.points[0].xyz)


@pytest.mark.rendering
def test_photo_table_rejects_concurrent_save(window):
    """The photogrammetry table does not overwrite a file saved meanwhile."""

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "photogrammetry")
    rows = dlg.photo.rows()
    rows[0]["note"] = "checked"
    dlg.photo.set_rows(rows)
    save_photogrammetry(w.project_state.view.root, PhotoSet([PhotoPoint("ZX1", (0.0, 0.0, 0.0))]))  # the CLI, meanwhile
    with pytest.raises(UserError, match="changed since"):
        dlg.save()
    assert [p.name for p in load_photogrammetry(w.project_state.view.root).points] == ["ZX1"]


@pytest.mark.rendering
def test_invalid_photo_row_blocks_save(window):
    """A photogrammetry row with an error stops the save."""

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "photogrammetry")
    rows = dlg.photo.rows()
    rows.append({"name": rows[0]["name"], "x": "1", "y": "2", "z": "abc", "sx": "", "sy": "", "sz": "",
                 "use": "true", "note": "", "source": "typed"})
    dlg.photo.set_rows(rows)
    dlg.recheck()
    assert dlg.errors["photogrammetry"] == 1 and "to fix" in dlg.save_btn.text()
    with pytest.raises(UserError, match="fix the rows"):
        dlg.save()


@pytest.mark.rendering
def test_vendor_points_build_objects(open_inputs, tmp_path_factory, qtbot):
    """Create objects directly from the imported photo points."""

    settings = CloudetSettings(name_rules=sample_name_rules())
    w = open_inputs(lambda project: save_settings(project, settings))
    csv = tmp_path_factory.mktemp("in") / "marker_points.csv"
    csv.write_text(VENDOR, encoding="utf-8")
    w.dialogs.run = _accept()
    w.register_panes.inputs.read_photogrammetry_file(csv)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    w.register_panes.objects_tab.actions.create()
    wait_for_result(qtbot, lambda: not w.job_queue.sequence.busy)
    assert w.name_rules.dialog is None
    objs = load_objects(w.project_state.view.root)
    assert objs is not None
    assert {o.symbol for o in objs.objects} >= {"BL1", "BOX"}  # made from the names just read
    assert "ZBL1D11" in {n for o in objs.objects for f in o.faces for n in f.photo}


@pytest.mark.rendering
def test_use_is_first_column(window):
    """Use is the first column in each table."""

    dialog = TableDialog(window, window.register_panes.inputs, "cones")
    for table in (dialog.cones.table, dialog.photo.table, dialog.world_table):
        assert table.model().headerData(0, Qt.Horizontal) == "use"


@pytest.mark.rendering
def test_headerless_paste_matches_parser(window):
    """Pasting without a header matches the cone parser."""

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "cones")
    t = dlg.cones.table
    text = "scan_1\tT9\t1.5\t2.5\t3.5\t0.04\tfalse\tcone\tby hand\nscan_2\tT9\t1.6\t2.5\t3.5\t\ttrue\tcone\t"
    before, _ = parse_rows(text, source="pasted")  # the order of rows without a header: unchanged
    n0 = t.model().rowCount()
    dlg.add_text("cones", text, source="pasted")
    got = dlg.cones.rows()[n0:]
    keys = ("scan", "id", "x", "y", "z", "sigma", "use", "class", "note")
    assert [{k: r[k] for k in keys} for r in got] == [{k: r[k] for k in keys} for r in before]
    assert t.model().index(n0, 0).data(Qt.CheckStateRole) == Qt.Unchecked and t.model().index(n0 + 1, 0).data(Qt.CheckStateRole) == Qt.Checked
    assert t.model().index(n0, 1).data() == "scan_1" and t.model().index(n0, 2).data() == "T9"
    t.model().setData(t.model().index(n0, 0), Qt.Checked, Qt.CheckStateRole)  # ticked by hand: the row reads use true, marked typed
    r = dlg.cones.rows()[n0]
    assert r["use"] == "true" and r["source"].startswith("typed")


@pytest.mark.rendering
def test_unassigned_is_reserved(window, monkeypatch, qtbot):
    """New object cannot use the unassigned name."""

    pane = window.register_panes.objects_tab
    window.show()
    window.set_workspace("register")
    window.register_panes.tabs.setCurrentWidget(pane.page)
    window.actions.raise_errors = False
    root = window.project_state.view.root
    paths = (objects_path(root), operation_history_path(root))
    previous = {path: path.read_bytes() if path.is_file() else None for path in paths}
    actions = (window.edit_history.action, window.edit_history.redo_action)
    undo = [(action.text(), action.isEnabled()) for action in actions]

    def answer(dialog):
        assert isinstance(dialog, QInputDialog)
        dialog.setTextValue("Unassigned")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", answer)
    button = next(button for button in pane.edit_buttons if button.text() == "New object…")
    button.click()

    status = window.statusBar()
    wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and status.isVisible()
                    and "Unassigned is reserved for faces without an object." in status.currentMessage())
    assert not objects_path(root).is_file()
    assert {path: path.read_bytes() if path.is_file() else None for path in paths} == previous
    assert [(action.text(), action.isEnabled()) for action in actions] == undo
