"""scans.json: model, I/O, id generation."""

from __future__ import annotations

import json

import pytest

from cloudet.registration import (
    Scan,
    ScanSet,
    is_valid_scan_id,
    load_scans,
    resolve_cloud_path,
    save_scans,
    scan_set_from_files,
    scans_path,
)


def test_roundtrip_and_terse_file(tmp_path):
    ss = ScanSet(
        [
            Scan("scan_1", "ply/a.ply", label="位置 1", fixed=True, n_points=12),
            Scan("scan_2", "ply/b.ply"),
            Scan("scan_16", "ply/c.ply", enabled=False),
        ]
    )
    path = save_scans(tmp_path, ss)
    assert path == scans_path(tmp_path) == tmp_path / "scans.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["version"] == 1 and doc["units"] == "mm"
    # defaults are not written, so the file stays easy to read by hand
    assert doc["scans"][1] == {"id": "scan_2", "cloud": "ply/b.ply"}
    assert doc["scans"][2]["enabled"] is False
    assert "位置 1" in path.read_text(encoding="utf-8")  # not \u-escaped
    back = load_scans(tmp_path)
    assert back.scans == ss.scans
    assert back.ids() == ["scan_1", "scan_2", "scan_16"]
    assert [s.id for s in back.enabled()] == ["scan_1", "scan_2"]
    assert [s.id for s in back.fixed()] == ["scan_1"]
    assert "scan_2" in back and "nope" not in back
    assert back.get("scan_2").cloud == "ply/b.ply"
    with pytest.raises(KeyError):
        back.get("nope")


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


def test_scan_requires_cloud_and_sane_n_points():
    with pytest.raises(ValueError, match="cloud"):
        Scan("s", "  ")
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
        ({"scans": [{"cloud": "a.ply"}]}, "missing 'id'"),
        ({"scans": [{"id": "a"}]}, "missing 'cloud'"),
        ({"scans": ["a"]}, "must be an object"),
        ({"scans": [{"id": "a b", "cloud": "x"}]}, "invalid scan id"),
    ]:
        p.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            load_scans(tmp_path)


def test_load_tolerates_bom_and_unknown_keys(tmp_path):
    (tmp_path / "scans.json").write_bytes(
        b"\xef\xbb\xbf" + json.dumps(
            {"scans": [{"id": "a", "cloud": "a.ply", "future_key": 1}]}
        ).encode()
    )
    assert load_scans(tmp_path).ids() == ["a"]


def test_resolve_cloud_path(tmp_path):
    rel = Scan("a", "ply/a.ply")
    assert resolve_cloud_path(tmp_path, rel) == tmp_path / "ply" / "a.ply"
    absolute = Scan("b", str(tmp_path / "x" / "b.ply"))
    assert resolve_cloud_path("/elsewhere", absolute) == tmp_path / "x" / "b.ply"


def test_scan_set_from_files_numbered_natural_order(tmp_path):
    files = [
        tmp_path / "ply" / f"survey_upstream_surface_scan_{n}.ply"
        for n in (10, 2, 1)
    ]
    ss = scan_set_from_files(tmp_path, files)
    assert ss.ids() == ["scan_1", "scan_2", "scan_10"]  # natural, not lexical
    assert ss.scans[0].cloud == "ply/survey_upstream_surface_scan_1.ply"
    assert [s.fixed for s in ss.scans] == [True, False, False]
    assert all(s.enabled for s in ss.scans)


def test_scan_set_from_files_fixed_first_off_and_no_sort(tmp_path):
    files = [tmp_path / "b_2.ply", tmp_path / "a_1.ply"]
    ss = scan_set_from_files(tmp_path, files, fixed_first=False, sort=False)
    assert ss.ids() == ["scan_2", "scan_1"]
    assert not any(s.fixed for s in ss.scans)


def test_scan_set_from_files_falls_back_to_stems(tmp_path):
    # numbers collide (both end in 1) -> use sanitised stems instead
    ss = scan_set_from_files(tmp_path, [tmp_path / "up 1.ply", tmp_path / "down_1.ply"])
    assert sorted(ss.ids()) == ["down_1", "up_1"]
    # no numbers at all
    ss = scan_set_from_files(tmp_path, [tmp_path / "left.ply", tmp_path / "right.ply"])
    assert ss.ids() == ["left", "right"]


def test_scan_set_from_files_unique_ids_on_stem_collision(tmp_path):
    ss = scan_set_from_files(
        tmp_path, [tmp_path / "x" / "scan.ply", tmp_path / "y" / "scan.ply"]
    )
    assert ss.ids() == ["scan", "scan_2"]


def test_scan_set_from_files_paths_outside_project_stay_usable(tmp_path):
    proj = tmp_path / "proj"
    cloud = tmp_path / "data" / "s_1.ply"
    ss = scan_set_from_files(proj, [cloud])
    assert resolve_cloud_path(proj, ss.scans[0]).resolve() == cloud.resolve()


def test_scan_set_from_files_rejects_empty_and_repeats(tmp_path):
    with pytest.raises(ValueError, match="no point cloud"):
        scan_set_from_files(tmp_path, [])
    with pytest.raises(ValueError, match="more than once"):
        scan_set_from_files(tmp_path, [tmp_path / "a_1.ply", tmp_path / "a_1.ply"])


# --- the same scans.json on macOS, Linux and Windows ----------------------------------------------

import ntpath  # noqa: E402
import shutil  # noqa: E402
from pathlib import PureWindowsPath  # noqa: E402

from cloudet.registration.scans import _relative_cloud_path  # noqa: E402


def test_relative_cloud_paths_resolve_on_windows():
    proj = PureWindowsPath(r"D:\survey\20261118\cloudet_survey")
    for cloud in ("../ply/scan_5.ply", r"..\ply\scan_5.ply", "./../ply//scan_5.ply"):
        p = resolve_cloud_path(proj, Scan("scan_5", cloud), path_type=PureWindowsPath)
        assert isinstance(p, PureWindowsPath)
        assert ntpath.normpath(str(p)) == r"D:\survey\20261118\ply\scan_5.ply", cloud


def test_a_path_written_on_windows_resolves_on_macos_and_linux(tmp_path):
    proj = tmp_path / "cloudet_survey"
    proj.mkdir()
    (tmp_path / "ply").mkdir()
    (tmp_path / "ply" / "scan_5.ply").write_bytes(b"ply\n")
    p = resolve_cloud_path(proj, Scan("scan_5", r"..\ply\scan_5.ply"))
    assert p == proj / ".." / "ply" / "scan_5.ply" and p.is_file()


def test_absolute_cloud_paths_are_never_joined_to_the_project():
    win = PureWindowsPath(r"D:\survey\cloudet_survey")
    assert resolve_cloud_path(win, Scan("a", r"E:\ply\a.ply"), path_type=PureWindowsPath) == \
        PureWindowsPath(r"E:\ply\a.ply")
    assert resolve_cloud_path(win, Scan("a", "E:/ply/a.ply"), path_type=PureWindowsPath) == \
        PureWindowsPath(r"E:\ply\a.ply")
    assert resolve_cloud_path(win, Scan("a", r"\\server\share\a.ply"), path_type=PureWindowsPath) == \
        PureWindowsPath(r"\\server\share\a.ply")
    # a macOS absolute path read on Windows names that path (missing there), not D:\Volumes\...
    p = resolve_cloud_path(win, Scan("a", "/media/scans/ply/a.ply"), path_type=PureWindowsPath)
    assert "survey" not in str(p) and str(p).replace("\\", "/").endswith("/media/scans/ply/a.ply")
    # and a Windows absolute path read on macOS is not put under the project either
    p = resolve_cloud_path("/example/project", Scan("a", r"E:\ply\a.ply"))
    assert "proj" not in str(p)


def test_scans_added_on_windows_are_written_with_forward_slashes():
    proj = r"D:\survey\20261118\cloudet_survey"
    assert _relative_cloud_path(proj, r"D:\survey\20261118\ply\scan_5.ply", pathmod=ntpath) == "../ply/scan_5.ply"
    assert _relative_cloud_path(proj, r"D:\survey\20261118\cloudet_survey\ply\a.ply", pathmod=ntpath) == "ply/a.ply"
    # another drive: no relative path exists, the absolute one is kept (forward slashes)
    assert _relative_cloud_path(proj, r"E:\ply\scan_5.ply", pathmod=ntpath) == "E:/ply/scan_5.ply"


def test_project_and_clouds_moved_together_still_resolve(tmp_path):
    """The move to an external disk: project and ply/ side by side keep working."""
    a = tmp_path / "internal" / "20261118"
    (a / "ply").mkdir(parents=True)
    (a / "ply" / "scan_5.ply").write_bytes(b"ply\n")
    save_scans(a / "cloudet_survey", scan_set_from_files(a / "cloudet_survey", [a / "ply" / "scan_5.ply"]))
    assert json.loads(scans_path(a / "cloudet_survey").read_text())["scans"][0]["cloud"] == "../ply/scan_5.ply"
    b = tmp_path / "ssd" / "20261118"
    shutil.copytree(a, b)
    shutil.rmtree(a)
    s = load_scans(b / "cloudet_survey").scans[0]
    assert resolve_cloud_path(b / "cloudet_survey", s).is_file()


def test_the_same_cloud_written_two_ways_is_one_file():
    from cloudet.registration.checks import check_scans

    issues = check_scans(ScanSet([Scan("a", "../ply/a.ply", fixed=True), Scan("b", r"..\ply\a.ply")]))
    assert [i.code for i in issues if i.code == "duplicate_cloud"] == ["duplicate_cloud"]
