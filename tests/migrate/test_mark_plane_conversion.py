"""The one-time conversion retains Mark geometry, markers and object links."""

import json
import subprocess
import sys

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.files import file_digest
from cloudet.data.formats import MARKERS, MARK_PLANE_CONVERSION, OBJECTS, load_payload, store_payload
from cloudet.data.layout import scan_dir
from cloudet.migrate.mark_plane_conversion import convert_mark_planes, unassigned_markers
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.markers import markers_path
from cloudet.data.object_face_records import face_source_records
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.mark_planes.availability import old_mark_work
from cloudet.migrate.previous_mark_records import MARK_CONVERSION_INDEX
from cloudet.data.project_updates import recover_project_update
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.surfaces.mark_surfaces import mark_planes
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
    path.write_text(json.dumps(document))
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
    assert main(["convert-project", str(root)]) == 0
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
    assert main(["convert-project", str(root)]) == 0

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
    convert_mark_planes(root)
    records = {entry: entry.stat().st_mtime_ns for entry in (scan / "planes").iterdir()}
    assert convert_mark_planes(root) == ()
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


def test_finishing_archives_only_old_folder(previous_project):
    """Finishing an earlier conversion moves only the old folder."""
    root, scan = previous_project
    convert_mark_planes(root)
    groups = scan / "groups"
    archived = root / ".before-mark-plane-conversion" / groups.relative_to(root)
    archived.replace(groups)
    originals = {path: path.read_bytes() for path in (scan / "planes").iterdir()}
    report = (root / MARK_CONVERSION_INDEX).read_bytes()

    assert convert_mark_planes(root) == ()

    assert archived.is_dir()
    assert not groups.exists()
    assert all(path.read_bytes() == contents for path, contents in originals.items())
    assert (root / MARK_CONVERSION_INDEX).read_bytes() == report


def test_partial_conversion_cannot_archive(previous_project):
    """A report and one of several planes cannot archive the old records."""
    from cloudet.data.mark_planes.files import commit_planes

    root, scan = previous_project
    convert_mark_planes(root)
    commit_planes(scan, lambda _staging: None, replaced={1, 2})
    groups = scan / "groups"
    archived = root / ".before-mark-plane-conversion" / groups.relative_to(root)
    archived.replace(groups)
    originals = {path.name: file_digest(path) for path in groups.iterdir()}

    with pytest.raises(ValueError, match="cannot verify every previous fit"):
        convert_mark_planes(root)

    assert {path.name: file_digest(path) for path in groups.iterdir()} == originals
    assert old_mark_work(root)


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
    assert "cloudet convert-project" in capsys.readouterr().err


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
    path.write_text(json.dumps({"version": 3, "observations": [
        {"scan": "a", "marker": "S001", "xyz": [0., 0., 0.15], "class": "sticker", "note": "same/cir0"},
        {"scan": "a", "marker": "S002", "xyz": [5., 0., 0.15], "class": "sticker", "note": "same/cir0"},
        {"scan": "a", "marker": "S003", "xyz": [2.5, 0., 0.15], "class": "sticker", "note": "same/cir0", "use": False},
    ]}))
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
    assert main(["convert-project", str(root)]) == 0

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


def test_resumes_after_first_cloud(previous_project):
    """Conversion can resume after its first generated cloud."""
    root, scan = previous_project
    interrupt = """
import os
import sys
from cloudet.migrate import mark_plane_conversion as conversion

write = conversion.write_atomic

def stop_after_first_cloud(target, encode):
    result = write(target, encode)
    if target.suffix == ".ply":
        os._exit(73)
    return result

conversion.write_atomic = stop_after_first_cloud
conversion.convert_mark_planes(sys.argv[1])
"""
    process = subprocess.run([sys.executable, "-B", "-c", interrupt, str(root)], check=False)
    assert process.returncode == 73

    assert len(convert_mark_planes(root)) == 3
    planes, unreadable = scan_plane_files(scan)
    assert len(planes) == 3 and not unreadable
    assert not old_mark_work(root)


def test_copied_report_keeps_pending_groups(previous_project, capsys):
    """Copying the conversion report does not convert saved groups."""
    root, scan = previous_project
    (scan / "planes").mkdir()
    objects_path(root).unlink()
    store_payload(root / MARK_CONVERSION_INDEX, MARK_PLANE_CONVERSION,
                  {"converted": [{"scan": "a", "group": "G2", "fit": 0, "plane": "p0"}]})

    assert old_mark_work(root, scan=scan)
    assert main(["evaluate-faces", str(root)]) == 1
    assert "cloudet convert-project" in capsys.readouterr().err


def test_interrupted_archive_restores_groups(previous_project):
    """An interrupted archive move restores the active groups."""
    root, scan = previous_project
    groups = scan / "groups"
    original = {path.name: file_digest(path) for path in groups.iterdir()}
    interrupt = """
import os
import sys
from pathlib import Path
from cloudet.data import project_updates
from cloudet.migrate.mark_plane_conversion import convert_mark_planes

publish = project_updates.publish_generation

def stop_after_move(staged):
    moves = tuple(staged)
    publish(moves)
    if any(Path(source).name == "groups" for source, _ in moves):
        os._exit(73)

project_updates.publish_generation = stop_after_move
convert_mark_planes(sys.argv[1])
"""
    process = subprocess.run([sys.executable, "-B", "-c", interrupt, str(root)], check=False)
    assert process.returncode == 73
    assert not groups.exists()

    recover_project_update(root)

    assert {path.name: file_digest(path) for path in groups.iterdir()} == original
    assert old_mark_work(root)
    assert not list((scan / "planes").glob("plane_*.json"))


def test_old_objects_trigger_conversion(previous_project, capsys):
    """Replacing objects with an old record prompts conversion."""
    root, _ = previous_project
    objects = objects_path(root)
    previous = objects.read_bytes()
    convert_mark_planes(root)
    objects.write_bytes(previous)

    assert main(["evaluate-faces", str(root)]) == 1
    assert "cloudet convert-project" in capsys.readouterr().err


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
