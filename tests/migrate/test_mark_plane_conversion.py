"""The one-time conversion retains Mark geometry, markers and object links."""


import json
import numpy as np
import pytest

from tests.support.project_records import write_project_record
from cloudet.cli import main
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.files import capture_reads, file_digest
from cloudet.data.formats import GROUP, MARKERS, MARK_PLANE_CONVERSION, OBJECTS, load_payload, store_payload
from cloudet.data.layout import scan_dir
from cloudet.migrate.mark_plane_conversion import convert_mark_planes, unassigned_markers
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.markers import markers_path
from cloudet.data.object_face_records import face_source_records, stored_object_faces
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.operation_controls import UNDO_OPERATION
from cloudet.data.operations.operation_history import PROJECT_SEED, operation_history_path, read_operation_history
from cloudet.data.mark_planes.availability import old_mark_work
from cloudet.data.records import read_record
from cloudet.migrate.conversion_notice import project_conversion_notice
from cloudet.migrate.previous_mark_records import MARK_CONVERSION_INDEX
from cloudet.migrate.project_formats import migrate_project
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.measure.face_source_points import read_source_points
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.surfaces.mark_surfaces import mark_planes
from tests.migrate.test_catalogue_undos import renamed_faces, save_recorded_faces
from tests.migrate.test_history_inputs import recorded_project
from tests.support.survey_testbed import fixed_adjustment, picked_project


def _old_group(scan, number, heights, *, marker=False, old_coefficients=False):
    groups = scan / "groups"
    groups.mkdir(parents=True, exist_ok=True)
    stem = f"group_{number:03d}"
    record = groups / f"{stem}.json"
    points = np.array([[0, 0, height] for height in heights] + [[1, 0, 0], [0, 1, 0]], dtype=float)
    write_ply_xyz(groups / f"{stem}.ply", points)
    np.save(groups / f"{stem}_indices.npy", np.arange(len(points)))
    fits = []
    for index, height in enumerate(heights):
        attachment = f"{stem}_p{index}_indices.npy"
        np.save(groups / attachment, np.array([index]))
        coefficients = {"abcd": [0, 0, 1, -height]} if old_coefficients else {"normal": [0, 0, 1], "d": -height}
        fits.append({"plane_index": index, **coefficients, "inlier_indices_file": attachment})
    circles = ([{"circle_index": 4, "support_plane_index": 1, "center": [0, 0, heights[1]],
                 "normal": [0, 0, 1], "diameter_mm": 20.32,
                 "dot": {"face_xyz": [0, 0, heights[1]], "height_mm": 0.15, "normal": [0, 0, 1]}}]
               if marker else [])
    record.write_text(json.dumps({"version": 2, "group_id": number, "name": f"G{number}",
                                  "num_points": len(points), "fit": {"planes": fits, "circles": circles}}))
    return record


@pytest.fixture
def previous_project(tmp_path):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True)]))
    scan = scan_dir(tmp_path, "a")
    first = _old_group(scan, 2, [0, 1.2], marker=True)
    _old_group(scan, 4, [2.0])
    markers = markers_path(tmp_path)
    markers.parent.mkdir(exist_ok=True)
    markers.write_text(json.dumps({"version": 3, "observations": [
        {"scan": "a", "marker": "S001", "xyz": [0, 0, 1.35], "class": "sticker", "note": "G2/cir4; kept"},
    ]}))
    objects = objects_path(tmp_path)
    objects.parent.mkdir(exist_ok=True)
    objects.write_text(json.dumps({"version": 1, "objects": [], "unassigned": [
        {"id": "face", "name": "Face", "photo": [], "sources": [
            {"kind": "mark", "scan": "a", "group_id": 2, "plane_index": 1, "group": "G2",
             "fingerprint": file_digest(first)},
        ]},
    ]}))
    return tmp_path, scan


def test_extra_fits_follow_primary_planes(previous_project):
    """Additional fits follow the primary planes."""
    root, scan = previous_project
    assert old_mark_work(root)
    mapping = convert_mark_planes(root)
    assert [(row["group"], row["fit"], row["plane"]) for row in mapping] == [
        ("G2", 0, "p0"), ("G4", 0, "p1"), ("G2", 1, "p2"),
    ]
    planes, unreadable = scan_plane_files(scan)
    assert not unreadable
    assert [row.doc["fit"]["plane"]["d"] for row in planes] == [0, -2.0, -1.2]
    np.testing.assert_array_equal(np.load(planes[2].inliers["plane", None]), [1])


def test_links_track_supporting_plane(previous_project):
    """Marker links follow the supporting plane."""
    root, _ = previous_project
    convert_mark_planes(root)
    marker, = load_payload(markers_path(root), MARKERS)["observations"]
    assert (marker["plane_id"], marker["circle_index"], marker["note"]) == (2, 4, "p2/cir4; kept")


def test_conversion_updates_decision_regions(previous_project):
    root, _ = previous_project
    path = objects_path(root)
    document = json.loads(path.read_bytes())
    face, = document["unassigned"]
    source = dict(face["sources"][0])
    face["decisions"] = {"scope": [dict(source)], "scope_photo": [],
                         "excluded_regions": [{"region": dict(source), "reason": {"reason": "gap"}}]}
    write_project_record(path, OBJECTS, document)
    convert_mark_planes(root)

    face, = load_payload(path, OBJECTS)["unassigned"]
    assert [row["plane_id"] for row in face_source_records(face)] == [2, 2, 2]
    assert convert_mark_planes(root) == ()


@pytest.fixture
def named_groups(previous_project):
    root, scan = previous_project
    for number, name in ((2, "Survey fit D"), (4, "Panel edge")):
        path = scan / "groups" / f"group_{number:03d}.json"
        doc = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(doc, name=name)))
    return root, scan


def test_report_lists_inherited_names(named_groups, capsys):
    root, _ = named_groups
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert main(["migrate", str(root), "--dry-run"]) == 0
    assert "a\tSurvey fit D\t1\tSurvey fit D p1" in capsys.readouterr().out
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    assert main(["migrate", str(root)]) == 0
    rows = [(entry["group"], entry["fit"], entry["plane"])
            for entry in load_payload(root / MARK_CONVERSION_INDEX, MARK_PLANE_CONVERSION)["converted"]]
    assert rows == [
        ("Survey fit D", 0, "Survey fit D"), ("Panel edge", 0, "Panel edge"),
        ("Survey fit D", 1, "Survey fit D p1"),
    ]
    assert "a\tSurvey fit D\t1\tSurvey fit D p1" in capsys.readouterr().out


def test_measure_label_keeps_group_name(named_groups):
    """The measure source label inherits the group name."""
    root, _ = named_groups
    convert_mark_planes(root)

    source, = load_objects(root).face("face").sources
    assert source.label() == "a: Mark plane Survey fit D p1"


def test_register_list_keeps_group_names(named_groups):
    """The register plane listing inherits group names."""
    root, _ = named_groups
    convert_mark_planes(root)

    assert [mark.plane for mark in mark_planes(root)] == ["Survey fit D", "Panel edge", "Survey fit D p1"]


def test_default_names_use_plane_number(named_groups):
    """Default like group names follow the new plane number."""
    root, scan = named_groups
    record = scan / "groups" / "group_002.json"
    record.write_text(json.dumps(dict(json.loads(record.read_bytes()), name="G7")))

    assert [(row["fit"], row["plane"]) for row in convert_mark_planes(root) if row["group"] == "G7"] == [
        (0, "p0"), (1, "p2"),
    ]


def test_report_distinguishes_repeated_names(repeated_marker_names, capsys):
    """Conversion report disambiguates repeated plane names."""
    root = repeated_marker_names
    assert main(["migrate", str(root)]) == 0

    rows = load_payload(root / MARK_CONVERSION_INDEX, MARK_PLANE_CONVERSION)["converted"]
    assert [row["plane"] for row in rows] == ["same", "same (2)"]
    assert "a\tsame\t0\tsame (2)" in capsys.readouterr().out


def test_object_fingerprint_tracks_record(previous_project):
    """Object link fingerprint follows the converted record."""
    root, scan = previous_project
    convert_mark_planes(root)
    source, = load_payload(objects_path(root), OBJECTS)["unassigned"][0]["sources"]
    record = scan / "planes" / "plane_002.json"
    assert (source["plane_id"], source["plane"], source["fingerprint"]) == (2, "p2", file_digest(record))


def test_wrapped_group_keeps_assignment(previous_project):
    root, _ = previous_project
    migrate_project(root)
    convert_mark_planes(root)
    source, = load_objects(root).face("face").sources

    with capture_reads() as records:
        points = read_source_points(root, source, {}, records)

    np.testing.assert_allclose(points, [[0., 0., 1.2]])


def test_changed_group_keeps_stale_warning(previous_project):
    root, scan = previous_project
    migrate_project(root)
    path = scan / "groups" / "group_002.json"
    document = load_payload(path, GROUP)
    document["fit"]["planes"][1]["d"] += 0.1
    store_payload(path, GROUP, document, root=root)
    convert_mark_planes(root)
    source, = load_objects(root).face("face").sources

    with capture_reads() as records, pytest.raises(InvalidMeasurement, match="changed after assignment"):
        read_source_points(root, source, {}, records)


def test_conversion_keeps_original_records(previous_project):
    root, scan = previous_project
    group_folder = scan / "groups"
    original = {path.name: path.read_bytes() for path in group_folder.iterdir()}
    markers = markers_path(root)
    contents = markers.read_bytes()
    convert_mark_planes(root)
    backup = root / ".before-mark-plane-conversion"
    assert not group_folder.exists()
    archived = backup / group_folder.relative_to(root)
    assert {path.name: path.read_bytes() for path in archived.iterdir()} == original
    assert (backup / markers.relative_to(root)).read_bytes() == contents


def test_converted_project_is_left_alone(previous_project):
    root, scan = previous_project
    assert main(["migrate", str(root)]) == 0
    seed, = read_operation_history(root).operations
    assert seed.kind == PROJECT_SEED
    records = {entry: entry.stat().st_mtime_ns for entry in (scan / "planes").iterdir()}
    history_path = operation_history_path(root)
    records[history_path] = history_path.stat().st_mtime_ns
    assert main(["migrate", str(root)]) == 0
    assert not old_mark_work(root)
    assert all(entry.stat().st_mtime_ns == stamp for entry, stamp in records.items())


def test_converted_edit_keeps_name(named_groups):
    """A converted plane keeps its edited name."""
    from cloudet.data.formats import MARK_PLANE

    root, scan = named_groups
    convert_mark_planes(root)
    plane = scan / "planes" / "plane_001.json"
    edited = load_payload(plane, MARK_PLANE)
    store_payload(plane, MARK_PLANE, dict(edited, name="Edited panel"), root=root)

    assert convert_mark_planes(root) == ()
    assert load_payload(plane, MARK_PLANE)["name"] == "Edited panel"


def test_converted_edits_need_no_conversion(previous_project):
    """Editing converted planes does not require conversion."""
    from cloudet.data.formats import MARK_PLANE
    from cloudet.data.mark_planes.files import commit_planes

    root, scan = previous_project
    convert_mark_planes(root)
    plane = scan / "planes" / "plane_001.json"
    renamed = load_payload(plane, MARK_PLANE)
    renamed["name"] = "Renamed"
    store_payload(plane, MARK_PLANE, renamed, root=root)
    commit_planes(scan, lambda _staging: None, replaced={0, 2})

    assert not old_mark_work(root)


def test_late_group_requires_conversion(previous_project):
    """A group added after conversion requires conversion."""
    root, scan = previous_project
    convert_mark_planes(root)

    _old_group(scan, 7, [13.])

    assert old_mark_work(root)


@pytest.mark.parametrize("flags", [(), ("--estimate-delta",)])
def test_cli_refuses_active_groups(previous_project, capsys, flags):
    """Cli refuses a project that still has groups."""
    root, _ = previous_project

    assert main(["evaluate-faces", str(root), *flags]) == 1
    assert "cloudet migrate" in capsys.readouterr().err


def test_cli_accepts_empty_catalogue(tmp_path, capsys):
    """Cli accepts an empty plane catalogue."""
    picked_project(tmp_path)
    fixed_adjustment(tmp_path, "empty")

    assert main(["evaluate-faces", str(tmp_path)]) == 0
    assert "0 faces" in capsys.readouterr().out


@pytest.fixture
def repeated_marker_names(tmp_path):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True)]))
    scan = scan_dir(tmp_path, "a")
    for index, centre in enumerate(([0., 0., 0.], [5., 0., 0.])):
        record = _old_group(scan, index, [0])
        old = json.loads(record.read_text())
        old["name"] = "same"
        old["fit"]["circles"] = [
            {"circle_index": 0, "center": centre, "normal": [0, 0, 1], "diameter_mm": 20.32,
             "dot": {"face_xyz": centre, "height_mm": 0.15, "normal": [0, 0, 1]}},
        ]
        record.write_text(json.dumps(old))
    path = markers_path(tmp_path)
    path.parent.mkdir(exist_ok=True)
    write_project_record(path, MARKERS, {"version": 3, "observations": [
        {"scan": "a", "marker": "S001", "xyz": [0., 0., 0.15], "class": "sticker", "note": "same/cir0"},
        {"scan": "a", "marker": "S002", "xyz": [5., 0., 0.15], "class": "sticker", "note": "same/cir0"},
        {"scan": "a", "marker": "S003", "xyz": [2.5, 0., 0.15], "class": "sticker", "note": "same/cir0", "use": False},
    ]})
    return tmp_path


def test_repeated_names_match_measured_dot(repeated_marker_names):
    """Repeated marker names use the measured dot."""
    root = repeated_marker_names
    convert_mark_planes(root)

    rows = load_payload(markers_path(root), MARKERS)["observations"]
    assert [(row["marker"], row.get("plane_id")) for row in rows] == [("S001", 0), ("S002", 1), ("S003", None)]


def test_report_names_unmatched_marker(repeated_marker_names, capsys):
    """Unmatched marker name is in the conversion report."""
    root = repeated_marker_names
    assert main(["migrate", str(root)]) == 0

    notices = unassigned_markers(root)
    assert [row["marker"] for row in notices] == ["S003"]
    assert "S003 · same/cir0: could not assign the marker by its centre" in capsys.readouterr().err


def test_unresolved_observations_keep_values(repeated_marker_names):
    """Unresolved observations keep their exported values."""
    path = markers_path(repeated_marker_names)
    before = load_payload(path, MARKERS)["observations"]
    convert_mark_planes(repeated_marker_names)

    after = load_payload(path, MARKERS)["observations"]
    for field in ("xyz", "scan", "marker", "class", "use"):
        assert [row.get(field) for row in after] == [row.get(field) for row in before]
    assert "plane_id" not in after[2] and "circle_index" not in after[2]


def test_copied_report_keeps_pending_groups(previous_project, capsys):
    """Copying the conversion report does not convert saved groups."""
    root, scan = previous_project
    (scan / "planes").mkdir()
    objects_path(root).unlink()
    store_payload(root / MARK_CONVERSION_INDEX, MARK_PLANE_CONVERSION,
                  {"converted": [{"scan": "a", "group": "G2", "fit": 0, "plane": "p0"}]})

    assert old_mark_work(root, scan=scan)
    assert main(["evaluate-faces", str(root)]) == 1
    assert "cloudet migrate" in capsys.readouterr().err


def test_old_objects_trigger_conversion(previous_project, capsys):
    """Replacing objects with an old record prompts conversion."""
    root, _ = previous_project
    objects = objects_path(root)
    previous = json.loads(objects.read_bytes())
    convert_mark_planes(root)
    store_payload(objects, OBJECTS, previous)

    assert main(["evaluate-faces", str(root)]) == 1
    assert "cloudet migrate" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [(), ("--estimate-delta",)])
def test_face_export_preserves_scan_records(tmp_path, capsys, flags):
    """Face export cannot replace scan records."""
    from cloudet.data.scans import scans_path

    picked_project(tmp_path)
    fixed_adjustment(tmp_path, "empty")
    destination = scans_path(tmp_path)
    original = destination.read_bytes()

    assert main(["evaluate-faces", str(tmp_path), *flags, "--json", str(destination)]) == 1
    assert "outside the project records" in capsys.readouterr().err
    assert destination.read_bytes() == original


def test_reexport_keeps_rounded_decision(repeated_marker_names):
    """Reexport retains the rounded sticker decision."""
    from dataclasses import replace

    from cloudet.data.markers import load_markers, save_markers
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
    from cloudet.mark.sticker_table import export_markers, sticker_table

    root = repeated_marker_names
    for number in (0, 1):
        legacy = scan_dir(root, "a") / "groups" / f"group_{number:03d}.json"
        saved_group = json.loads(legacy.read_text())
        circle = saved_group["fit"]["circles"][0]
        circle.update(reasons=["circular_feature"], status="ok")
        circle["dot"]["n_dot"] = 60
        legacy.write_text(json.dumps(saved_group))
    markers = load_markers(root)
    first = replace(markers.observations[0], xyz=(.0000005, 0., .15), normal=(0., 0., 1.),
                    face_xyz=(0., 0., 0.), offset_mm=.15, use=False, note="same/cir0; kept out by hand")
    assert first.has_dot_point() and first.dot_point_error() is None
    save_markers(root, replace(markers, observations=[first, *markers.observations[1:]]))
    pair = MatchPair("P1", "S001", (0., 0., .15), fixed=True, excluded=True, note="reviewed")
    matches = save_matches(root, MatchResult(Similarity(np.eye(3), np.zeros(3)), [pair], 2.))
    before = matches.read_bytes()

    convert_mark_planes(root)
    _, merged = sticker_table(root, ("a",), {})
    export_markers(root, merged)

    by_name = {row.marker: row for row in load_markers(root).observations}
    assert by_name["S001"].circle_key == ("a", 0, 0)
    assert not by_name["S001"].use
    assert by_name["S001"].note.endswith("; kept out by hand")
    assert by_name["S002"].circle_key == ("a", 1, 0)
    assert by_name["S002"].use
    assert matches.read_bytes() == before


def test_keeps_catalogue_evidence(recorded_project):
    root, _, _ = recorded_project
    _old_group(scan_dir(root, "scan"), 8, [2.5])
    catalogue = objects_path(root)
    migrate_project(root)
    verified = catalogue.read_bytes()

    convert_mark_planes(root)

    assert catalogue.read_bytes() == verified
    assert project_conversion_notice(root) is None
    assert migrate_project(root) == []


@pytest.fixture
def groups_with_saved_undo(renamed_faces):
    root, actions, objects = renamed_faces
    save_recorded_faces(root, actions, objects)
    _old_group(scan_dir(root, "scan"), 8, [2.5, 3.0])
    return root


def test_previews_with_pending_undo(groups_with_saved_undo, capsys):
    root = groups_with_saved_undo
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    assert main(["migrate", str(root), "--dry-run"]) == 0
    assert "scan\tG8\t0\tp0" in capsys.readouterr().out
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_converts_with_pending_undo(groups_with_saved_undo):
    root = groups_with_saved_undo

    assert main(["migrate", str(root)]) == 0

    assert not old_mark_work(root)
    assert read_operation_history(root).operations[-1].kind == UNDO_OPERATION
    objects = load_objects(root)
    assert (objects.face("left").name, objects.face("right").name) == ("Edited left", "Right")
    assert migrate_project(root) == []


@pytest.mark.parametrize("retain_receipt", [True, False])
def test_refuses_unrecorded_catalogue(recorded_project, retain_receipt):
    root, history_path, _ = recorded_project
    group_path = _old_group(scan_dir(root, "scan"), 8, [2.5])
    catalogue = objects_path(root)
    receipts = read_record(catalogue, OBJECTS)["inputs"] if retain_receipt else ()
    payload = load_payload(catalogue, OBJECTS)
    faces = stored_object_faces(payload)
    next(face for face in faces if face["id"] == "right")["name"] = "Outside the history"
    store_payload(catalogue, OBJECTS, payload, root=root, inputs=receipts)
    protected = {path: path.read_bytes() for path in (catalogue, history_path, group_path)}

    with pytest.raises(ValueError, match="operations.json"):
        migrate_project(root)
    with pytest.raises(ValueError, match="migrate"):
        convert_mark_planes(root)

    assert all(path.read_bytes() == contents for path, contents in protected.items())
