"""The one-time conversion retains Mark geometry, markers and object links."""

import json

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.files import file_digest
from cloudet.data.formats import MARKERS, OBJECTS, load_payload
from cloudet.data.layout import scan_dir
from cloudet.data.mark_plane_conversion import convert_mark_planes, old_mark_work
from cloudet.data.mark_planes.files import scan_plane_files
from cloudet.data.markers import markers_path
from cloudet.data.object_storage import objects_path
from cloudet.data.scans import Scan, ScanSet, save_scans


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
                 "normal": [0, 0, 1], "diameter_mm": 20.32}] if marker else [])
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
        {"scan": "a", "marker": "S001", "xyz": [0, 0, 1.2], "class": "sticker", "note": "G2/cir4; kept"},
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


def test_additional_fits_follow_the_primary_planes(previous_project):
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


def test_marker_links_follow_the_supporting_plane(previous_project):
    root, _ = previous_project
    convert_mark_planes(root)
    marker, = load_payload(markers_path(root), MARKERS)["observations"]
    assert (marker["plane_id"], marker["circle_index"], marker["note"]) == (2, 4, "p2/cir4; kept")


def test_object_link_fingerprint_follows_the_converted_record(previous_project):
    root, scan = previous_project
    convert_mark_planes(root)
    source, = load_payload(objects_path(root), OBJECTS)["unassigned"][0]["sources"]
    record = scan / "planes" / "plane_002.json"
    assert (source["plane_id"], source["plane"], source["fingerprint"]) == (2, "p2", file_digest(record))


def test_conversion_keeps_original_records(previous_project):
    root, scan = previous_project
    original = {path: path.read_bytes() for path in (scan / "groups").iterdir()}
    markers = markers_path(root)
    contents = markers.read_bytes()
    convert_mark_planes(root)
    assert all(path.read_bytes() == value for path, value in original.items())
    assert (root / ".before-mark-plane-conversion" / markers.relative_to(root)).read_bytes() == contents


def test_converted_project_is_left_alone(previous_project):
    root, scan = previous_project
    convert_mark_planes(root)
    records = {entry: entry.stat().st_mtime_ns for entry in (scan / "planes").iterdir()}
    assert convert_mark_planes(root) == ()
    assert not old_mark_work(root)
    assert all(entry.stat().st_mtime_ns == stamp for entry, stamp in records.items())
