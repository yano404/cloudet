"""Edit Register inputs through the Observations controls and dialogs."""

from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from photo_testbed import make_photo_window, qapp, sample_edges, write_photo_project  # noqa: E402,F401

VENDOR = ("Point Label,X,Y,Z,Sigma X,Sigma Y,Sigma Z\n"
          "ZBL1D11,133.324,140.803,-6606.566,0.222,0.099,0.157\n"
          "ZBL1D12,122.863,-134.503,-6606.598,0.398,0.184,0.267\n"
          "ZBL1D13,-0.887,-145.95,-6606.691,0.242,0.112,0.176\n"
          "ZBOXL11,10.0,20.0,-6000.0,0.2,0.2,0.2\n"
          "XYZ9,1.0,2.0,3.0,,,\n")


@pytest.fixture
def two_photo_points(tmp_path):
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry

    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("A", (1., 2., 3.)), PhotoPoint("B", (4., 5., 6.))]))
    return tmp_path


def test_sequential_exclusions_can_both_be_undone(two_photo_points):
    from cloudet.data.photo_edits import set_point_use
    from cloudet.data.photogrammetry import load_photogrammetry

    project = two_photo_points
    _, first = set_point_use(project, {"A": False})
    _, second = set_point_use(project, {"B": False})

    set_point_use(project, {"B": True}, expected_points=second)
    set_point_use(project, {"A": True}, expected_points=first)

    assert {point.name for point in load_photogrammetry(project).used()} == {"A", "B"}


def test_undo_refuses_to_change_a_point_edited_after_exclusion(two_photo_points):
    from cloudet.data.photo_edits import TableChangedMeanwhile, set_point_use
    from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry

    project = two_photo_points
    _, saved = set_point_use(project, {"A": False})
    photo = load_photogrammetry(project)
    photo.points[0] = replace(photo.points[0], xyz=(1., 2., 4.))
    save_photogrammetry(project, photo)

    with pytest.raises(TableChangedMeanwhile, match="selected points changed"):
        set_point_use(project, {"A": True}, expected_points=saved)
    assert load_photogrammetry(project).get("A") == photo.points[0]


def test_catalogue_command_refuses_changed_photo_coordinates(two_photo_points):
    from cloudet.core.calculation_errors import CalculationRefused
    from cloudet.data.photogrammetry import load_photogrammetry, save_photogrammetry
    from cloudet.register.object_tree import load_objects_browser, require_browser_inputs

    project = two_photo_points
    browser = load_objects_browser(project)
    photo = load_photogrammetry(project)
    photo.points[0] = replace(photo.points[0], xyz=(1., 2., 4.))
    save_photogrammetry(project, photo)

    with pytest.raises(CalculationRefused, match="object scene changed"):
        require_browser_inputs(browser)


@pytest.fixture
def paired_photo_points(two_photo_points):
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches

    root = two_photo_points
    save_markers(root, MarkerSet([
        Observation("scan", name, xyz, kind="sticker", normal=(0., 0., 1.), offset_mm=0., face_xyz=xyz)
        for name, xyz in (("first", (1., 2., 3.)), ("second", (4., 5., 6.)))
    ]))
    identity = Similarity(np.eye(3), np.zeros(3))
    save_matches(root, MatchResult(identity, [MatchPair("A", "first"), MatchPair("B", "second")], 2.))
    return root


def _exclude_point(root, name):
    from cloudet.data.files import FileVersion
    from cloudet.data.photogrammetry import photogrammetry_path
    from cloudet.register.photo_inclusion import exclude_points_and_pairs

    version = FileVersion.from_stat(photogrammetry_path(root).stat())
    return exclude_points_and_pairs(root, (name,), expected_version=version)


def test_leaving_out_a_paired_point_keeps_the_other_adjustment_observation(paired_photo_points):
    from cloudet.data.markers import load_markers
    from cloudet.data.settings import RegistrationParams
    from cloudet.register.photo_matching import photogrammetry_observations

    root = paired_photo_points
    _exclude_point(root, "A")

    observations = photogrammetry_observations(root, RegistrationParams(use_photogrammetry=True), load_markers(root))
    assert observations.names == ("B",)


def test_two_exclusions_restore_their_pairs_in_reverse_order(paired_photo_points):
    from cloudet.data.photo_matches import load_matches
    from cloudet.data.photogrammetry import load_photogrammetry

    root = paired_photo_points
    first, second = _exclude_point(root, "A"), _exclude_point(root, "B")
    second.undo(root)
    first.undo(root)

    assert {pair.photo for pair in load_matches(root).used_pairs()} == {"A", "B"}
    assert {point.name for point in load_photogrammetry(root).used()} == {"A", "B"}


@pytest.fixture
def window(make_photo_window, monkeypatch):
    from cloudet.register import overlaps as edges_mod

    monkeypatch.setattr(edges_mod, "load_edges", lambda root, scans=None: sample_edges({("scan_1", "scan_2"): (20, 9000)}))
    return make_photo_window()


def _accept(seen=None):
    from PySide6.QtWidgets import QDialog

    def run(dlg):
        if seen is not None:
            seen.append(dlg)
        return QDialog.Accepted
    return run


@pytest.mark.rendering
def test_selecting_multiple_polyworks_files_previews_mappings_then_saves(window, tmp_path):
    from PySide6.QtWidgets import QLabel

    from cloudet.data.references import load_references
    from cloudet.data.markers import load_markers
    from cloudet.data.scans import load_scans

    files = [tmp_path / name for name in ("markers_位置1.txt", "markers_位置 2 (3).txt", "markers_位置 15.txt")]
    for i, file in enumerate(files, 1):
        file.write_text(f"P{i}-T12,{i},2,3\n", encoding="utf-8")

    def confirm(dlg):
        assert dlg.table.cellWidget(0, 2).findChild(QLabel).text() == "scan_1"
        assert dlg.table.cellWidget(2, 2).findChild(QLabel).text() == "—"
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
def test_the_window_reads_the_vendor_file_into_the_same_photogrammetry_json_as_the_cli(window, tmp_path_factory):
    from cloudet.cli import main
    from cloudet.data.photogrammetry import photogrammetry_path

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
    from hashlib import sha256
    for key in ("format", "version", "units", "body"):
        assert cli[key] == gui[key]
    assert gui["inputs"][0]["digest"] == cli["inputs"][0]["digest"] == sha256(csv.read_bytes()).hexdigest()
    doc = gui["body"]
    assert [p["name"] for p in doc["points"]] == ["ZBL1D11", "ZBL1D12", "ZBL1D13", "ZBOXL11", "XYZ9"]
    assert doc["points"][0]["covariance_mm2"][0][0] == pytest.approx(0.222 ** 2)  # σ per axis kept
    # the table shows one row a point, those tied to no sticker too
    w.register_panes.table.set_kind("photogrammetry")
    status = {w.register_panes.table.table.item(i, 3).text().split(" ")[0]: w.register_panes.table.table.item(i, w.register_panes.table.STATUS).text()
              for i in range(w.register_panes.table.table.rowCount())}
    assert set(status) == {"ZBL1D11", "ZBL1D12", "ZBL1D13", "ZBOXL11", "XYZ9"} and status["XYZ9"] == "no sticker"
    sig = {w.register_panes.table.table.item(i, 3).text().split(" ")[0]: w.register_panes.table.table.item(i, 5).text()
           for i in range(w.register_panes.table.table.rowCount())}
    assert sig["ZBL1D11"] == "0.22/0.10/0.16 (file)" and sig["XYZ9"] == "0.2 (setting)"


@pytest.fixture
def duplicate_photo_file(window, tmp_path_factory):
    source = tmp_path_factory.mktemp("in") / "twice.csv"
    source.write_text(VENDOR + "ZBL1D11,1,2,3,0.1,0.1,0.1\n", encoding="utf-8")
    window.dialogs.run = _accept()
    return source


@pytest.mark.rendering
def test_a_duplicate_photo_name_is_refused(window, duplicate_photo_file):
    from cloudet.gui.common.errors import UserError

    with pytest.raises(UserError, match="twice"):
        window.register_panes.inputs.read_photogrammetry_file(duplicate_photo_file)


@pytest.mark.rendering
def test_a_refused_photo_import_leaves_the_record_untouched(window, duplicate_photo_file):
    from cloudet.data.photogrammetry import photogrammetry_path
    from cloudet.gui.common.errors import UserError

    record = photogrammetry_path(window.project_state.view.root)
    before = record.read_bytes()
    with pytest.raises(UserError):
        window.register_panes.inputs.read_photogrammetry_file(duplicate_photo_file)
    assert record.read_bytes() == before


@pytest.mark.rendering
def test_read_file_rejects_a_header_without_points(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.data.photogrammetry import photogrammetry_path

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
def test_paste_rejects_a_table_without_points(window, text):
    from cloudet.gui.register.table_dialog import TableDialog

    dialog = TableDialog(window, window.register_panes.inputs, "photogrammetry")
    before = dialog.photo.rows()
    with pytest.raises(ValueError, match="no photogrammetry points"):
        dialog.add_text("photogrammetry", text, source="pasted")
    assert dialog.photo.rows() == before
    dialog.close()


@pytest.mark.rendering
def test_a_probe_value_with_sigma_per_axis_is_an_error_on_its_row_only(window):
    from cloudet.register.reference_points import load_reference_points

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
    from PySide6.QtWidgets import QLabel, QPlainTextEdit, QTextEdit

    out = [lb.text() for lb in dlg.findChildren(QLabel)]
    out += [t.toPlainText() for t in dlg.findChildren(QPlainTextEdit) + dlg.findChildren(QTextEdit)]
    return "\n".join(out)


def test_a_probe_value_without_sigma_is_told_not_counted_as_a_notice(tmp_path):
    from cloudet.register.reference_points import check_rows

    rows = [{"scan": s, "id": "T1", "x": "1", "y": "2", "z": "3", "sigma": "", "use": "true", "class": "cone",
             "note": "", "source": "typed"} for s in ("scan_1", "scan_2")]
    _, checks = check_rows(rows, ["scan_1", "scan_2"], default_sigma_mm=0.03)
    assert [c.level for c in checks] == ["info", "info"]
    assert checks[0].text == "T1: σ: file default 0.03 mm"
    _, old = check_rows(rows, ["scan_1", "scan_2"])  # loaded from saved observations
    assert [c.level for c in old] == ["notice", "notice"]


@pytest.mark.rendering
def test_the_table_dialog_counts_no_notice_for_the_file_default(window):
    from cloudet.gui.register.table_dialog import TableDialog

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "cones")
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "Probe values per scan"
    assert [dlg.tabs.tabText(i) for i in range(3)] == ["Photogrammetry", "Cone world coordinates",
                                                        "Probe values per scan"]
    assert dlg.notices["cones"] == []  # two rows without σ: told in the check column, not notices
    assert "σ: file default 0.03 mm" in dlg.cones.table.item(0, 10).text()
    assert "take the file's σ 0.03 mm" in dlg.summary.text()


@pytest.fixture
def edited_photo_table(window):
    from cloudet.gui.register.table_dialog import TableDialog
    from cloudet.data.photo_edits import load_point_edits
    from cloudet.data.photogrammetry import load_photogrammetry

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
def test_saved_photo_edit_preserves_the_other_rows(edited_photo_table):
    before, after, _, _ = edited_photo_table
    assert after.points[1:] == before.points[1:]


@pytest.mark.rendering
def test_saved_photo_edit_updates_the_coordinate(edited_photo_table):
    before, after, _, _ = edited_photo_table
    assert after.points[0].xyz[2] == pytest.approx(before.points[0].xyz[2] + 0.5)


@pytest.mark.rendering
def test_saved_photo_edit_records_the_previous_coordinate(edited_photo_table):
    before, _, name, edits = edited_photo_table
    assert len(edits) == 1
    assert edits[0]["target"] == name
    assert edits[0]["before"]["xyz"] == list(before.points[0].xyz)


@pytest.mark.rendering
def test_the_photogrammetry_table_does_not_overwrite_a_file_saved_meanwhile(window):
    from cloudet.gui.register.table_dialog import TableDialog
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
    from cloudet.gui.common.errors import UserError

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
def test_a_photogrammetry_row_with_an_error_stops_the_save(window):
    from cloudet.gui.register.table_dialog import TableDialog
    from cloudet.gui.common.errors import UserError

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
def test_from_the_vendor_file_to_the_objects_in_the_new_window_alone(window, tmp_path_factory):
    from cloudet.gui.register.name_rules_dialog import NameRulesDialog
    from cloudet.data.object_storage import load_objects
    from support import sample_name_rules
    from cloudet.data.settings import CloudetSettings, save_settings

    w = window
    csv = tmp_path_factory.mktemp("in") / "marker_points.csv"
    csv.write_text(VENDOR, encoding="utf-8")
    w.dialogs.run = _accept()
    w.register_panes.inputs.read_photogrammetry_file(csv)
    save_settings(w.project_state.view.root, CloudetSettings(name_rules=sample_name_rules()))
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    w.register_panes.objects_tab.create()
    dlg = w.name_rules.dialog
    assert isinstance(dlg, NameRulesDialog) and dlg.preview_table.rowCount()
    dlg.apply_button.click()
    objs = load_objects(w.project_state.view.root)
    assert objs is not None
    assert {o.id for o in objs.objects} >= {"BL1", "BOX"}  # made from the names just read
    assert "ZBL1D11" in {n for o in objs.objects for f in o.faces for n in f.photo}


@pytest.mark.rendering
def test_use_is_the_first_column_in_each_table(window):
    from cloudet.gui.register.table_dialog import TableDialog

    dialog = TableDialog(window, window.register_panes.inputs, "cones")
    for table in (dialog.cones.table, dialog.photo.table, dialog.world_table):
        assert table.horizontalHeaderItem(0).text() == "use"


@pytest.mark.rendering
def test_pasting_without_a_header_matches_the_cone_parser(window):
    from PySide6.QtCore import Qt

    from cloudet.gui.register.table_dialog import TableDialog
    from cloudet.register.reference_points import parse_rows

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "cones")
    t = dlg.cones.table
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


@pytest.mark.rendering
def test_register_settings_save_the_selected_object_id(window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QListWidget

    from cloudet.data.object_faces import Face, Obj
    from cloudet.data.objects import Objects
    from cloudet.data.object_storage import save_objects
    from cloudet.data.settings import load_settings

    project = window.project_state.view.root
    save_objects(project, Objects([Obj("fixture", "Fixture", faces=[Face("side", "Side", photo=("P1",))])]))
    settings = window.register_panes.register_settings
    settings.load(load_settings(project))

    def choose(dialog):
        assert dialog.windowTitle() == "Photogrammetry points left out of Adjust"
        row = dialog.findChild(QListWidget).item(0)
        assert row.text() == "Fixture"
        row.setCheckState(Qt.Checked)
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose)
    exclusions = settings.photo_exclusions
    exclusions.add.click()
    assert exclusions.table.item(0, 0).text() == "Fixture"
    assert exclusions.table.item(0, 1).text() == "1"
    assert load_settings(project).registration.photogrammetry_exclude == ()
    settings.apply_btn.click()

    assert load_settings(project).registration.photogrammetry_exclude == ("fixture",)


@pytest.mark.rendering
def test_photo_exclusion_choices_omit_objects_without_points(window, monkeypatch):
    from PySide6.QtWidgets import QDialog, QListWidget

    from cloudet.data.object_faces import Face, Obj
    from cloudet.data.objects import Objects
    from cloudet.data.object_storage import save_objects

    root = window.project_state.view.root
    save_objects(root, Objects([Obj("fixture", "Fixture", faces=[Face("side", "Side", photo=("P1",))]),
                                Obj("blank", "Blank")]))
    seen = []

    def inspect(dialog):
        choices = dialog.findChild(QListWidget)
        seen.extend(choices.item(index).text() for index in range(choices.count()))
        return QDialog.Rejected

    monkeypatch.setattr(window.dialogs, "run", inspect)
    tabs = window.register_panes.tabs
    settings_index = next(index for index in range(tabs.count()) if tabs.tabText(index) == "Settings")
    tabs.setCurrentIndex(settings_index)
    window.register_panes.register_settings.photo_exclusions.add.click()
    assert seen == ["Fixture"]


@pytest.mark.rendering
def test_removing_an_excluded_object_remains_a_draft_until_apply(window):
    from dataclasses import replace

    from cloudet.data.settings import load_settings, save_settings

    project = window.project_state.view.root
    saved = load_settings(project)
    save_settings(project, replace(saved, registration=replace(saved.registration, photogrammetry_exclude=("fixture",))))
    settings = window.register_panes.register_settings
    settings.load(load_settings(project))

    exclusions = settings.photo_exclusions
    exclusions.table.selectRow(0)
    exclusions.remove.click()

    assert "None left out" in exclusions.table.item(0, 0).text()
    assert load_settings(project).registration.photogrammetry_exclude == ("fixture",)
    settings.apply_btn.click()
    assert load_settings(project).registration.photogrammetry_exclude == ()


@pytest.mark.rendering
def test_new_object_cannot_use_the_unassigned_name(window, monkeypatch):
    from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox

    from cloudet.data.object_storage import objects_path

    pane = window.register_panes.objects_tab
    window.actions.raise_errors = False

    def answer(dialog):
        assert isinstance(dialog, QInputDialog)
        dialog.setTextValue("Unassigned")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", answer)
    button = next(button for button in pane.edit_buttons if button.text() == "New object…")
    button.click()

    warning, = window.findChildren(QMessageBox)
    assert "Unassigned is reserved" in warning.text()
    warning.close()
    assert not objects_path(window.project_state.view.root).is_file()
