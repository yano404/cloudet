"""scans.json: model, I/O, id generation."""

from __future__ import annotations

import json
import ntpath
import shutil
from pathlib import PureWindowsPath

import pytest

from cloudet.data.formats import SCANS
from cloudet.data.scans import (
    Scan,
    ScanSet,
    cloud_path_for_record,
    is_valid_scan_id,
    load_scans,
    natural_key,
    resolve_cloud_path,
    save_scans,
    scan_set_from_files,
    scans_path,
)
from tests.support.project_records import project_record_document, read_project_json, write_project_record


@pytest.mark.parametrize("labels", [
    ["位置 ٢", "位置 10", "位置 ①"],
    ["位置 " + "1" * 5000, "位置 " + "9" * 5001],
])
def test_orders_free_form_names(labels):
    assert sorted(reversed(labels), key=natural_key) == labels


@pytest.fixture
def saved_scans(tmp_path):
    scans = ScanSet(
        [
            Scan("scan_1", "ply/a.ply", label="位置 1", fixed=True, n_points=12),
            Scan("scan_2", "ply/b.ply"),
            Scan("scan_16", "ply/c.ply", enabled=False),
        ]
    )
    return save_scans(tmp_path, scans), scans


def test_catalogue_omits_default_values(saved_scans, tmp_path):
    path, _ = saved_scans
    assert path == scans_path(tmp_path) == tmp_path / "scans.json"
    doc = read_project_json(path)
    assert doc["version"] == 1 and doc["units"] == "mm"
    # defaults are not written, so the file stays easy to read by hand
    assert doc["scans"][1] == {"id": "scan_2", "cloud": "ply/b.ply"}
    assert doc["scans"][2]["enabled"] is False
    assert "位置 1" in path.read_text(encoding="utf-8")  # not \u-escaped


def test_saved_catalogue_restores_scan_order(saved_scans, tmp_path):
    _, original = saved_scans
    restored = load_scans(tmp_path)
    assert restored.scans == original.scans
    assert restored.ids() == ["scan_1", "scan_2", "scan_16"]


def test_enabled_view_omits_disabled_scans(saved_scans, tmp_path):
    """Enabled scans exclude disabled entries."""
    assert [scan.id for scan in load_scans(tmp_path).enabled()] == ["scan_1", "scan_2"]


def test_fixed_scans_exclude_free_entries(saved_scans, tmp_path):
    assert [scan.id for scan in load_scans(tmp_path).fixed()] == ["scan_1"]


def test_lookup_uses_known_ids(saved_scans, tmp_path):
    scans = load_scans(tmp_path)
    assert "scan_2" in scans
    assert scans.get("scan_2").cloud == "ply/b.ply"


def test_lookup_rejects_unknown_ids(saved_scans, tmp_path):
    scans = load_scans(tmp_path)
    assert "nope" not in scans
    with pytest.raises(KeyError):
        scans.get("nope")


def test_load_missing_returns_none(tmp_path):
    assert load_scans(tmp_path) is None


@pytest.mark.parametrize("good", ["scan_1", "A-b.c_2", "7"])
def test_valid_ids(good):
    assert is_valid_scan_id(good)


@pytest.mark.parametrize("bad", ["", "a b", "位置1", "a/b", "a:b"])
def test_invalid_ids(bad):
    assert not is_valid_scan_id(bad)
    with pytest.raises(ValueError, match="invalid scan id"):
        Scan(bad, "x.ply")


def test_scan_requires_a_cloud():
    with pytest.raises(ValueError, match="cloud"):
        Scan("s", "  ")


def test_scan_refuses_a_negative_point_count():
    with pytest.raises(ValueError, match="n_points"):
        Scan("s", "x.ply", n_points=-1)


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="duplicate scan id"):
        ScanSet([Scan("a", "1.ply"), Scan("a", "2.ply")])


def test_load_rejects_bad_documents(tmp_path):
    p = tmp_path / "scans.json"
    for doc, msg in [
        ([], "top level"),
        ({"version": 99, "scans": []}, "unsupported scans version"),
        ({"units": "m", "scans": []}, "units"),
        ({"scans": "x"}, "'scans' must be a list"),
        ({"scans": [{"cloud": "a.ply"}]}, "missing or repeated scan ID"),
        ({"scans": [{"id": "a"}]}, r"\.cloud: expected a path"),
        ({"scans": ["a"]}, "must be an object"),
        ({"scans": [{"id": "a b", "cloud": "x"}]}, "invalid scan id"),
    ]:
        if isinstance(doc, dict):
            write_project_record(p, SCANS, doc)
        else:
            p.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            load_scans(tmp_path)


@pytest.mark.parametrize("bom, extras", [
    (b"\xef\xbb\xbf", {}),
    (b"", {"future_key": 1}),
    (b"\xef\xbb\xbf", {"future_key": 1}),
], ids=["byte-order-mark", "unrecognised-key", "both"])
def test_load_tolerates_catalogue_extensions(tmp_path, bom, extras):
    (tmp_path / "scans.json").write_bytes(
        bom + json.dumps(
            project_record_document(SCANS, {"scans": [{"id": "a", "cloud": "a.ply", **extras}]})
        ).encode()
    )
    assert load_scans(tmp_path).ids() == ["a"]


def test_resolve_cloud_path(tmp_path):
    rel = Scan("a", "ply/a.ply")
    assert resolve_cloud_path(tmp_path, rel) == tmp_path / "ply" / "a.ply"
    absolute = Scan("b", str(tmp_path / "x" / "b.ply"))
    assert resolve_cloud_path("/elsewhere", absolute) == tmp_path / "x" / "b.ply"


def test_numbered_filenames_sort_naturally(tmp_path):
    """Scan set from files numbered natural order."""
    files = [
        tmp_path / "ply" / f"survey_surface_scan_{n}.ply"
        for n in (10, 2, 1)
    ]
    ss = scan_set_from_files(tmp_path, files)
    assert ss.ids() == ["scan_1", "scan_2", "scan_10"]  # natural, not lexical
    assert ss.scans[0].cloud == "ply/survey_surface_scan_1.ply"
    assert [s.fixed for s in ss.scans] == [True, False, False]
    assert all(s.enabled for s in ss.scans)


@pytest.fixture
def catalogue_in_file_order(tmp_path):
    files = [tmp_path / "b_2.ply", tmp_path / "a_1.ply"]
    return scan_set_from_files(tmp_path, files, fixed_first=False, sort=False)


def test_catalogue_keeps_file_order(catalogue_in_file_order):
    """Unsorted catalogue keeps the file order."""
    assert catalogue_in_file_order.ids() == ["scan_2", "scan_1"]


def test_catalogue_allows_no_fixed_scan(catalogue_in_file_order):
    """Catalogue can start without a fixed scan."""
    assert not any(scan.fixed for scan in catalogue_in_file_order.scans)


def test_file_import_uses_stem_as_id(tmp_path):
    # numbers collide (both end in 1) -> use sanitised stems instead
    """Scan set from files falls back to stems."""
    ss = scan_set_from_files(tmp_path, [tmp_path / "up 1.ply", tmp_path / "down_1.ply"])
    assert sorted(ss.ids()) == ["down_1", "up_1"]
    # no numbers at all
    ss = scan_set_from_files(tmp_path, [tmp_path / "left.ply", tmp_path / "right.ply"])
    assert ss.ids() == ["left", "right"]


def test_stem_collision_gets_unique_id(tmp_path):
    """Scan set from files unique ids on stem collision."""
    ss = scan_set_from_files(
        tmp_path, [tmp_path / "x" / "scan.ply", tmp_path / "y" / "scan.ply"]
    )
    assert ss.ids() == ["scan", "scan_2"]


def test_external_cloud_paths_stay_usable(tmp_path):
    """Scan set from files paths outside project stay usable."""
    proj = tmp_path / "proj"
    cloud = tmp_path / "data" / "s_1.ply"
    ss = scan_set_from_files(proj, [cloud])
    assert resolve_cloud_path(proj, ss.scans[0]).resolve() == cloud.resolve()


def test_import_requires_at_least_one_cloud(tmp_path):
    with pytest.raises(ValueError, match="no point cloud"):
        scan_set_from_files(tmp_path, [])


def test_import_refuses_repeated_paths(tmp_path):
    with pytest.raises(ValueError, match="more than once"):
        scan_set_from_files(tmp_path, [tmp_path / "a_1.ply", tmp_path / "a_1.ply"])


def test_relative_paths_resolve_on_windows():
    """Relative cloud paths resolve on windows."""
    proj = PureWindowsPath(r"D:\survey\20261118\survey_project")
    for cloud in ("../ply/scan_5.ply", r"..\ply\scan_5.ply", "./../ply//scan_5.ply"):
        p = resolve_cloud_path(proj, Scan("scan_5", cloud), path_type=PureWindowsPath)
        assert isinstance(p, PureWindowsPath)
        assert ntpath.normpath(str(p)) == r"D:\survey\20261118\ply\scan_5.ply", cloud


def test_windows_paths_resolve_on_posix(tmp_path):
    """Windows relative paths resolve on posix."""
    proj = tmp_path / "survey_project"
    proj.mkdir()
    (tmp_path / "ply").mkdir()
    (tmp_path / "ply" / "scan_5.ply").write_bytes(b"ply\n")
    p = resolve_cloud_path(proj, Scan("scan_5", r"..\ply\scan_5.ply"))
    assert p == proj / ".." / "ply" / "scan_5.ply" and p.is_file()


def test_absolute_paths_stay_absolute():
    """Absolute cloud paths are never joined to the project."""
    window = PureWindowsPath(r"D:\survey\survey_project")
    assert resolve_cloud_path(window, Scan("a", r"E:\ply\a.ply"), path_type=PureWindowsPath) == \
        PureWindowsPath(r"E:\ply\a.ply")
    assert resolve_cloud_path(window, Scan("a", "E:/ply/a.ply"), path_type=PureWindowsPath) == \
        PureWindowsPath(r"E:\ply\a.ply")
    assert resolve_cloud_path(window, Scan("a", r"\\server\share\a.ply"), path_type=PureWindowsPath) == \
        PureWindowsPath(r"\\server\share\a.ply")
    # a macOS absolute path read on Windows names that path (missing there), not D:\Volumes\...
    p = resolve_cloud_path(window, Scan("a", "/storage/clouds/ply/a.ply"), path_type=PureWindowsPath)
    assert "survey" not in str(p) and str(p).replace("\\", "/").endswith("/storage/clouds/ply/a.ply")
    # and a Windows absolute path read on macOS is not put under the project either
    p = resolve_cloud_path("/survey/projects/example", Scan("a", r"E:\ply\a.ply"))
    assert "proj" not in str(p)


def test_windows_paths_use_forward_slashes():
    """Scans added on windows are written with forward slashes."""
    proj = r"D:\survey\20261118\survey_project"
    assert cloud_path_for_record(proj, r"D:\survey\20261118\ply\scan_5.ply", pathmod=ntpath) == "../ply/scan_5.ply"
    assert cloud_path_for_record(proj, r"D:\survey\20261118\survey_project\ply\a.ply", pathmod=ntpath) == "ply/a.ply"
    # another drive: no relative path exists, the absolute one is kept (forward slashes)
    assert cloud_path_for_record(proj, r"E:\ply\scan_5.ply", pathmod=ntpath) == "E:/ply/scan_5.ply"


def test_relative_paths_allow_relocation(tmp_path):
    """The move to an external disk: project and ply/ side by side keep working.

    Relative cloud paths survive project relocation.
    """
    a = tmp_path / "internal" / "20261118"
    (a / "ply").mkdir(parents=True)
    (a / "ply" / "scan_5.ply").write_bytes(b"ply\n")
    save_scans(a / "survey_project", scan_set_from_files(a / "survey_project", [a / "ply" / "scan_5.ply"]))
    assert read_project_json(scans_path(a / "survey_project"))["scans"][0]["cloud"] == "../ply/scan_5.ply"
    b = tmp_path / "ssd" / "20261118"
    shutil.copytree(a, b)
    a.rename(tmp_path / "original_project")
    assert not a.exists()
    s = load_scans(b / "survey_project").scans[0]
    assert resolve_cloud_path(b / "survey_project", s).is_file()

