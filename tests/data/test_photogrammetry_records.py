from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest
from cloudet.cli import main
from cloudet.data.formats import PHOTOGRAMMETRY, store_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory, read_operation_history, save_operation_history
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_edits import (
    apply_photo_rows, photogrammetry_digest, point_rows, save_imported_points, save_point_table, validate_photo_rows,
)
from cloudet.data.photo_tables import (
    describe_photogrammetry,
    parse_photogrammetry_text,
    photogrammetry_warnings,
    read_photogrammetry_csv,
)
from cloudet.register.photo_history import undo_photo_registration
from cloudet.data.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    load_photogrammetry,
    photogrammetry_path,
    photogrammetry_payload,
    photogrammetry_update_paths,
    save_photogrammetry,
)
from cloudet.data.records import previous_record_path
from tests.support.project_records import read_project_json, write_project_record


def test_first_import_can_be_reversed(tmp_path):
    project = tmp_path
    points = PhotoSet([PhotoPoint("P1", (1.0, 2.0, 3.0))])
    save_imported_points(project, points, "survey.csv")
    history = read_operation_history(project)

    undo_photo_registration(project, history.latest_undo_candidate().identity)

    assert load_photogrammetry(project) is None


def test_recorded_absence_allows_first_undo(tmp_path):
    seed = record_operation(PROJECT_SEED, values={"register": {}, "input_versions": {"photogrammetry": {"path": None}}})
    save_operation_history(tmp_path, OperationHistory((seed,)), expected_version=None)
    record_older_import(tmp_path, PhotoSet([PhotoPoint("P1", (1., 2., 3.))]))
    history = read_operation_history(tmp_path)

    undo_photo_registration(tmp_path, history.latest_undo_candidate().identity)

    assert load_photogrammetry(tmp_path) is None


def test_reimport_restores_both_ordered_points(tmp_path):
    project = tmp_path
    original = PhotoSet([PhotoPoint("P1", (1.0, 2.0, 3.0)), PhotoPoint("P2", (4.0, 5.0, 6.0))], sigma_mm=0.4)
    save_imported_points(project, original, "initial.csv")
    edited, changes = apply_photo_rows(original, [], [PhotoPoint("P2", (9.0, 5.0, 6.0)), original.points[0]])
    save_point_table(project, edited, changes, based_on=photogrammetry_digest(project))
    save_imported_points(project, PhotoSet([PhotoPoint("P3", (1.0, 2.0, 3.0))]), "revision.csv")
    history = read_operation_history(project)

    undo_photo_registration(project, history.latest_undo_candidate().identity)

    assert load_photogrammetry(project) == edited


@pytest.fixture
def old_renamed_table(tmp_path):
    project = tmp_path
    points = PhotoSet([PhotoPoint(f"P{index}", (index, index, index)) for index in range(1, 5)])
    save_imported_points(project, points, "initial.csv")
    edited, changes = apply_photo_rows(points, [], [
        points.points[0], PhotoPoint("Renamed", (2, 2, 2)), *points.points[2:],
    ])
    rename = record_operation("register.photo.edit", values={"changes": changes})
    with publish_project_actions(project, (rename,), photogrammetry_update_paths(project)) as provenance:
        save_photogrammetry(project, edited, edits=changes, inputs=(provenance,))
    return project, edited


def record_older_import(project, points):
    imported = record_operation("register.photo.import", values={"points": photogrammetry_payload(points)})
    with publish_project_actions(project, (imported,), photogrammetry_update_paths(project)) as provenance:
        save_photogrammetry(project, points, inputs=(provenance,))
    return imported


@pytest.fixture
def imported_after_old_rename(old_renamed_table):
    project, edited = old_renamed_table
    replacement = PhotoSet([PhotoPoint("P5", (1, 2, 3))])
    return project, record_older_import(project, replacement), edited, replacement


def test_undo_recovers_the_prior_point_order(imported_after_old_rename):
    project, imported, edited, _ = imported_after_old_rename

    undo_photo_registration(project, imported.identity)

    assert load_photogrammetry(project) == edited


def test_undo_refuses_unverifiable_order(imported_after_old_rename):
    project, imported, _, replacement = imported_after_old_rename
    previous_record_path(photogrammetry_path(project)).unlink()

    with pytest.raises(ValueError, match="point order could not be verified"):
        undo_photo_registration(project, imported.identity)

    assert load_photogrammetry(project) == replacement


def test_undo_rejects_backup_from_later_import(old_renamed_table):
    project, edited = old_renamed_table
    first_order = [0, 2, 3, 1]
    second_order = [3, 2, 1, 0]
    first = PhotoSet([edited.points[index] for index in first_order])
    second = PhotoSet([edited.points[index] for index in second_order])
    first_import = record_older_import(project, first)
    second_import = record_older_import(project, second)
    undo_photo_registration(project, second_import.identity)
    expected_history = read_operation_history(project)

    with pytest.raises(ValueError, match="point order could not be verified"):
        undo_photo_registration(project, first_import.identity)

    assert (load_photogrammetry(project), read_operation_history(project)) == (first, expected_history)


def test_undo_refuses_an_incomplete_start(tmp_path):
    earlier = PhotoSet([PhotoPoint("P1", (1., 2., 3.))])
    current = PhotoSet([PhotoPoint("P2", (4., 5., 6.))])
    save_photogrammetry(tmp_path, earlier)
    seed = record_operation(PROJECT_SEED, values={"catalogue": {"objects": [], "unassigned": []}})
    save_operation_history(tmp_path, OperationHistory((seed,)), expected_version=None)
    save_imported_points(tmp_path, current, "points.csv")
    history = read_operation_history(tmp_path)

    with pytest.raises(ValueError, match="earlier photogrammetry table could not be verified"):
        undo_photo_registration(tmp_path, history.latest_undo_candidate().identity)

    assert (load_photogrammetry(tmp_path), read_operation_history(tmp_path)) == (current, history)


def test_undo_verifies_the_earlier_values(tmp_path):
    first = PhotoSet([PhotoPoint("P1", (1., 2., 3.))])
    changed = PhotoSet([PhotoPoint("P1", (4., 5., 6.))])
    latest = PhotoSet([PhotoPoint("P2", (7., 8., 9.))])
    save_imported_points(tmp_path, first, "first.csv")
    save_photogrammetry(tmp_path, changed)
    save_imported_points(tmp_path, latest, "second.csv")
    history = read_operation_history(tmp_path)

    with pytest.raises(ValueError, match="earlier photogrammetry values could not be verified"):
        undo_photo_registration(tmp_path, history.latest_undo_candidate().identity)

    assert load_photogrammetry(tmp_path) == latest


def test_points_file_round_trip(tmp_path):
    ps = PhotoSet([
        PhotoPoint("CODE12", (1.0, 2.0, 3.0)),
        PhotoPoint("P7", (4.0, 5.0, 6.0), sigma_mm=0.15, note="near the edge"),
        PhotoPoint("P8", (7.0, 8.0, 9.0), use=False,
                   covariance=((0.04, 0.001, 0.0), (0.001, 0.02, 0.0), (0.0, 0.0, 0.09))),
    ], sigma_mm=0.2)
    path = save_photogrammetry(tmp_path, ps)
    assert path == photogrammetry_path(tmp_path) == tmp_path / "registration" / "photogrammetry.json"
    doc = read_project_json(path)
    assert (doc["version"], doc["units"], doc["sigma_mm"]) == (1, "mm", 0.2)
    back = load_photogrammetry(tmp_path)
    assert back == ps
    assert [p.name for p in back.used()] == ["CODE12", "P7"]
    np.testing.assert_allclose(back.covariance_of(back.points[0]), 0.04 * np.eye(3))
    np.testing.assert_allclose(back.covariance_of(back.points[1]), 0.0225 * np.eye(3))
    np.testing.assert_allclose(back.covariance_of(back.points[2])[0, 1], 0.001)
    assert load_photogrammetry(tmp_path / "nothing") is None


def test_a_file_in_metres_is_read_in_mm(tmp_path):
    (tmp_path / "registration").mkdir()
    store_payload(photogrammetry_path(tmp_path), PHOTOGRAMMETRY, {
        "version": 1, "units": "m", "sigma_mm": 0.2,
        "points": [{"name": "A", "xyz": [1.0, 2.0, 0.5], "sigma_mm": 0.1}],
    })
    (p,) = load_photogrammetry(tmp_path).points
    assert p.xyz == (1000.0, 2000.0, 500.0) and p.sigma_mm == 0.1  # sigmas are always mm


@pytest.mark.parametrize("bad, why", [
    ({"points": [{"name": "A", "xyz": [0, 0, 0]}, {"name": "A", "xyz": [1, 0, 0]}]}, "twice"),
    ({"points": [{"name": "A", "xyz": [0, 0]}]}, "3 values"),
    ({"points": [{"name": "A", "xyz": [0, 0, 0], "covariance": [[1, 0, 0], [0, -1, 0], [0, 0, 1]]}]}, "positive"),
    ({"units": "furlong", "points": []}, "units"),
    ({"version": 9, "points": []}, "version"),
])
def test_a_malformed_points_file_is_refused(tmp_path, bad, why):
    (tmp_path / "registration").mkdir()
    write_project_record(photogrammetry_path(tmp_path), PHOTOGRAMMETRY, {"version": 1, "units": "mm", **bad})
    with pytest.raises(ValueError, match=why):
        load_photogrammetry(tmp_path)


@pytest.fixture
def points_with_optional_cells():
    text = (
        "name,x,y,z,sigma_mm,use,note\n"
        "A,1,2,3,0.1,,\n"
        "B,4,5,6,,no,scale bar\n"
    )
    return parse_photogrammetry_text(text)


def test_scalar_sigma_cell_is_retained(points_with_optional_cells):
    point, _ = points_with_optional_cells
    assert (point.name, point.xyz, point.sigma_mm, point.use) == ("A", (1.0, 2.0, 3.0), 0.1, True)


def test_exclusion_cells_keep_the_note(points_with_optional_cells):
    _, point = points_with_optional_cells
    assert (point.sigma_mm, point.use, point.note) == (None, False, "scale bar")


def test_axis_sigmas_are_read_from_tsv():
    point, = parse_photogrammetry_text("name\tx\ty\tz\tsx\tsy\tsz\nC\t1\t2\t3\t0.1\t0.2\t0.3\n")
    np.testing.assert_allclose(np.diag(point.covariance), [0.01, 0.04, 0.09])


def test_headerless_import_accepts_metres():
    """Headerless coordinates can be in metres."""
    point, = parse_photogrammetry_text("D,1.5,2.5,3.5\n", units="m")
    assert point.xyz == (1500.0, 2500.0, 3500.0)


def test_text_import_refuses_unknown_units():
    with pytest.raises(ValueError, match="units"):
        parse_photogrammetry_text("D,1,2,3\n", units="parsec")


REAL_HEADER = "Point Label,X,Y,Z,Sigma X,Sigma Y,Sigma Z"


EXAMPLE_CSV = os.environ.get("CLOUDET_TEST_PHOTOGRAMMETRY_CSV")


def _real_like(n=80, header=REAL_HEADER, sep=","):
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-3000, 3000, (n, 3))
    sig = rng.uniform(0.05, 0.4, (n, 3))
    rows = [sep.join([f"ZPN1L{10 + k}", *(f"{v:.3f}" for v in xyz[k]), *(f"{v:.3f}" for v in sig[k])]) for k in range(n)]
    return header.replace(",", sep) + "\n" + "\n".join(rows) + "\n", xyz, sig


@pytest.fixture
def labelled_table(tmp_path):
    text, xyz, sig = _real_like()
    path = tmp_path / "marker_points.csv"
    path.write_text(text)
    return read_photogrammetry_csv(path), xyz, sig


def test_point_label_header_reads_xyz(labelled_table):
    """Point label header reads the coordinates."""
    points, xyz, _ = labelled_table
    assert len(points) == 80 and points[0].name == "ZPN1L10"
    np.testing.assert_allclose([point.xyz for point in points], np.round(xyz, 3))


def test_axis_headers_read_point_sigmas(labelled_table):
    """Sigma axis headers read each points sigma."""
    points, _, sigmas = labelled_table
    np.testing.assert_allclose([np.sqrt(np.diag(point.covariance)) for point in points], np.round(sigmas, 3))


def test_summary_counts_own_sigma(labelled_table):
    """Summary counts points with their own sigma."""
    points, _, _ = labelled_table
    assert describe_photogrammetry(points, units="mm", default_sigma_mm=0.2) == ["80 points (mm), all with their own sigma"]


@pytest.mark.parametrize("header", [
    "Point Label,X (mm),Y (mm),Z (mm),Sigma X (mm),Sigma Y (mm),Sigma Z (mm)",
    "point-name, x [mm] , y [mm] , z [mm] ,std x,std y,std z",
    "LABEL,X,Y,Z,SD_X,SD_Y,SD_Z",
    "Point ID,X,Y,Z,σx,σy,σz",
    "Target,X,Y,Z,Std. X,Std. Y,Std. Z",
])
def test_coordinate_header_variants(header):
    text, xyz, sig = _real_like(5, header)
    pts = parse_photogrammetry_text(text)
    np.testing.assert_allclose([p.xyz for p in pts], np.round(xyz, 3))
    np.testing.assert_allclose([np.sqrt(np.diag(p.covariance)) for p in pts], np.round(sig, 3))


def test_tsv_with_byte_order_mark(tmp_path):
    text, _, sig = _real_like(6, sep="\t")
    path = tmp_path / "points.tsv"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    pts = read_photogrammetry_csv(path)
    assert [p.name for p in pts][:2] == ["ZPN1L10", "ZPN1L11"]
    np.testing.assert_allclose([np.sqrt(np.diag(p.covariance)) for p in pts], np.round(sig, 3))


def test_pasted_bom_keeps_point_names():
    """Pasting tsv with byte order mark keeps point names."""
    text, _, _ = _real_like(6, sep="\t")
    pasted = parse_photogrammetry_text("﻿" + text)
    assert [p.name for p in pasted] == [p.name for p in parse_photogrammetry_text(text)]


def test_missing_name_lists_known_columns():
    """Missing name error describes the available columns."""
    with pytest.raises(ValueError) as e:
        parse_photogrammetry_text("Nr.,X,Y,Z,Sigma X\n1,1,2,3,0.1\n")
    msg = str(e.value)
    assert "missing column(s): name" in msg
    assert "'Nr.', 'X', 'Y', 'Z', 'Sigma X'" in msg       # what was found
    assert "point_label" in msg and "label" in msg      # what is accepted


@pytest.mark.parametrize("text", ["", "name,x,y,z\n", ",,,\n"])
def test_empty_import_keeps_saved_points(tmp_path, capsys, text):
    """Empty import preserves the saved points."""
    source = tmp_path / "points.csv"
    command = ["photogrammetry", str(tmp_path), "import", str(source)]
    source.write_text("name,x,y,z\nP1,1,2,3\n")
    assert main(command) == 0
    target = photogrammetry_path(tmp_path)
    saved = target.read_bytes()

    source.write_text(text)
    assert main(command) == 1
    assert "no photogrammetry points" in capsys.readouterr().err
    assert target.read_bytes() == saved
    assert not target.with_suffix(".json.bak").exists()


def test_replacement_backs_up_record(tmp_path):
    """Replacing imported points backs up the previous record."""
    source = tmp_path / "points.csv"
    command = ["photogrammetry", str(tmp_path), "import", str(source)]
    source.write_text("P1,1,2,3\n")
    assert main(command) == 0
    target = photogrammetry_path(tmp_path)
    saved = target.read_bytes()

    source.write_text("P2,4,5,6\n")
    assert main(command) == 0
    assert target.with_suffix(".json.bak").read_bytes() == saved
    assert load_photogrammetry(tmp_path).points[0].name == "P2"


def test_dx_is_not_taken_for_a_sigma():
    (p,) = parse_photogrammetry_text("name,x,y,z,dx,dy,dz\nA,1,2,3,0.5,0.5,0.5\n")
    assert p.covariance is None and p.sigma_mm is None


@pytest.fixture
def points_with_a_close_pair():
    text = (REAL_HEADER + "\n"
            "ZBOXR17,-504.799,2.845,-3507.639,0.203,0.121,0.196\n"
            "ZBOXU14,-465.088,1.012,-3532.997,0.172,0.123,0.501\n"
            "ZBOXU15,-504.927,2.805,-3507.742,0.421,0.167,0.26\n"
            "FAR,0,0,0\n")
    return parse_photogrammetry_text(text)


def test_reading_keeps_nearby_measurements(points_with_a_close_pair):
    assert len(points_with_a_close_pair) == 4


def test_distance_warning_names_pair(points_with_a_close_pair):
    """Distance warning names the nearby pair."""
    warning, = photogrammetry_warnings(points_with_a_close_pair)
    assert "ZBOXR17 and ZBOXU15" in warning and "0.17 mm" in warning


def test_warning_preserves_whole_point_name():
    points = PhotoSet([PhotoPoint("Far", (10., 0., 0.)), PhotoPoint("A and B", (0., 0., 0.)),
                       PhotoPoint("C", (0.1, 0., 0.))])

    _, checks = validate_photo_rows(point_rows(points))

    notice, = (check for check in checks if check.level == "notice")
    assert (notice.row, notice.text) == (1, photogrammetry_warnings(points.points)[0])


def test_lower_threshold_clears_warning(points_with_a_close_pair):
    """Lower distance threshold leaves the pair unflagged."""
    assert photogrammetry_warnings(points_with_a_close_pair, same_point_mm=0.1) == []


def test_summary_reports_nearby_points(points_with_a_close_pair):
    """Summary includes nearby point warning."""
    warning, = photogrammetry_warnings(points_with_a_close_pair)
    lines = describe_photogrammetry(points_with_a_close_pair, default_sigma_mm=0.2)
    assert lines[0] == "4 points, 3 with their own sigma; 1 take the default sigma (0.2 mm)"
    assert lines[1:] == [f"warning: {warning}"]


def test_the_old_forms_still_read():
    text = "name,x,y,z,sx,sy,sz,use,note\nA,1,2,3,0.1,0.2,0.3,no,bar\n"
    (a,) = parse_photogrammetry_text(text)
    assert (a.name, a.xyz, a.use, a.note) == ("A", (1.0, 2.0, 3.0), False, "bar")
    np.testing.assert_allclose(np.diag(a.covariance), [0.01, 0.04, 0.09])
    (b,) = parse_photogrammetry_text("B,1,2,3\n")
    assert (b.name, b.xyz, b.covariance) == ("B", (1.0, 2.0, 3.0), None)
    (c,) = parse_photogrammetry_text("point,x_mm,y_mm,z_mm,sigma\nC,1,2,3,0.3\n")
    assert c.sigma_mm == 0.3


def test_the_delivered_file_reads_as_it_is():
    if not EXAMPLE_CSV or not Path(EXAMPLE_CSV).is_file():
        pytest.skip("no example photogrammetry file was supplied")
    pts = read_photogrammetry_csv(EXAMPLE_CSV)
    lines = describe_photogrammetry(pts, units="mm")
    # The file is updated as the survey goes on (80 points, then 90): check its form, not its count.
    assert len(pts) >= 80
    assert lines[0] == f"{len(pts)} points (mm), all with their own sigma"
    assert all("are" in line and "apart" in line for line in lines[1:])  # only two-name warnings follow


@pytest.mark.parametrize("cells", [
    "0.7,,0.9,true",
    "-0.3,0.4,0.5,true",
    "oops,0.4,0.5,true",
    "0.3,0.4,0.5,flase",
])
def test_refuses_ambiguous_cells(cells):
    with pytest.raises(ValueError, match=r"row 1"):
        parse_photogrammetry_text(f"name,x,y,z,sx,sy,sz,use\nP,1,2,3,{cells}\n")
