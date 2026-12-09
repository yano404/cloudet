"""Files the operating system leaves in a project (exFAT / shared disks) are never read, copied or counted."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.osfiles import glob_files, is_os_junk, list_dir

APPLEDOUBLE = b"\x00\x05\x16\x07" + b"\x00" * 4092  # what macOS writes as ._<name> on exFAT


def _junk(folder: Path, *names: str) -> None:
    """The files macOS / Windows would leave next to ``names`` in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / f"._{n}").write_bytes(APPLEDOUBLE)
    (folder / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    (folder / "Thumbs.db").write_bytes(b"\xd0\xcf")


@pytest.mark.parametrize(
    "name",
    ["._scan_5.ply", "._group_001.json", "._", ".DS_Store", "Thumbs.db", "THUMBS.DB", "desktop.ini",
     "$RECYCLE.BIN", "System Volume Information", ".Spotlight-V100", ".Trashes", ".fseventsd"],
)
def test_os_junk_names(name):
    assert is_os_junk(name)
    assert is_os_junk(Path("some") / "folder" / name)


@pytest.mark.parametrize("name", ["scan_5.ply", "group_001.json", ".groups-new", ".groups-old", "_x.ply",
                                  "a._b.ply", "index.json"])
def test_cloudet_names_are_not_junk(name):
    assert not is_os_junk(name)


def test_list_dir_and_glob_skip_junk(tmp_path):
    (tmp_path / "a.ply").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    _junk(tmp_path, "a.ply", "sub")
    assert [p.name for p in list_dir(tmp_path)] == ["a.ply", "sub"]
    assert [p.name for p in glob_files(tmp_path, "*.ply")] == ["a.ply"]
    assert sorted(p.name for p in glob_files(tmp_path, "*")) == ["a.ply", "sub"]


# --- every place that lists a folder --------------------------------------------------------------


def test_adding_scans_from_a_folder_skips_appledouble_clouds(tmp_path):
    from cloudet.data.scan_projects import ply_files_in

    xyz = np.zeros((3, 3), dtype=np.float32)
    for k in (1, 2, 10):
        write_ply_xyz(tmp_path / f"scan_{k}.ply", xyz)
    _junk(tmp_path, "scan_1.ply", "scan_2.ply", "scan_10.ply")
    assert [p.name for p in ply_files_in(tmp_path)] == ["scan_1.ply", "scan_2.ply", "scan_10.ply"]


def _group_doc(gid: int) -> dict:
    return {"group_id": gid, "fit": {"planes": []}}


def test_group_readers_ignore_junk(tmp_path):
    from cloudet.data.group_files import scan_group_docs

    g = tmp_path / "groups"
    g.mkdir()
    (g / "group_001.json").write_text(json.dumps(_group_doc(1)))
    np.save(g / "group_001_indices.npy", np.arange(3))
    _junk(g, "group_001.json", "group_001_indices.npy")
    docs, bad = scan_group_docs(tmp_path, editable=True)
    assert [d["group_id"] for d in docs] == [1] and bad == {}


def test_saving_groups_takes_junk_for_no_group_file_and_leaves_it(tmp_path):
    from cloudet.data.group_files import parse_name
    from cloudet.data.store import load_group_indices
    from support import save_group

    pts = np.zeros((4, 3))
    save_group(tmp_path, 1, "G1", points=pts, indices=np.arange(4), coarse_plane=None, clicked=None)
    g = tmp_path / "groups"
    names = [p.name for p in g.iterdir()]
    _junk(g, *names)
    assert all(parse_name(f"._{n}") is None for n in names)
    junk = {p.name: p.read_bytes() for p in g.iterdir() if is_os_junk(p)}
    save_group(tmp_path, 1, "G1", points=pts[:2], indices=np.arange(2), coarse_plane=None, clicked=None)
    np.testing.assert_array_equal(load_group_indices(tmp_path, 1), np.arange(2))
    for name, data in junk.items():  # neither read nor removed: they are the operating system's
        assert (g / name).read_bytes() == data, name


def test_store_listings_ignore_junk(tmp_path):
    from cloudet.data.group_files import scan_group_files

    g = tmp_path / "groups"
    g.mkdir()
    for gid in (1, 2):
        (g / f"group_{gid:03d}.json").write_text(json.dumps(_group_doc(gid)))
    _junk(g, "group_001.json", "group_002.json")
    groups, bad = scan_group_files(tmp_path)
    assert sorted(x.gid for x in groups) == [1, 2] and not bad


def test_importing_a_single_scan_project_does_not_copy_junk(tmp_path):
    from cloudet.data.scan_projects import import_single_project

    src = tmp_path / "single"
    (src / "groups").mkdir(parents=True)
    (src / "groups" / "group_001.json").write_text(json.dumps(_group_doc(1)))
    (src / "cache" / "display").mkdir(parents=True)
    (src / "cache" / "display" / "meta.json").write_text("{}")
    _junk(src / "groups", "group_001.json")
    _junk(src / "cache", "display")
    _junk(src / "cache" / "display", "meta.json")
    dest = import_single_project(tmp_path / "multi", "scan_1", src)
    copied = [p for p in dest.rglob("*") if is_os_junk(p)]
    assert copied == []
    assert (dest / "groups" / "group_001.json").is_file() and (dest / "cache" / "display" / "meta.json").is_file()


def test_legacy_cache_cleanup_preserves_foreign_files(tmp_path):
    import numpy as np

    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.spatial_cache import save_display_xyz

    cache = tmp_path / "cache"
    cache.mkdir()
    legacy = "display_v1_n100_numpy.npz"
    xyz = np.zeros((1, 3))
    np.savez(cache / legacy, xyz=xyz, metadata=np.array("{}"))
    foreign = cache / "analysis.npz"
    np.savez(foreign, xyz=xyz, metadata=np.array("{}"))
    _junk(cache, legacy)
    source = tmp_path / "cloud.ply"
    write_ply_xyz(source, xyz)

    assert save_display_xyz(tmp_path, xyz, source, len(xyz), voxel_size=1, max_points=100, backend="numpy")
    assert not (cache / legacy).exists()
    assert foreign.is_file()
    assert all((cache / filename).exists() for filename in (".DS_Store", f"._{legacy}", "Thumbs.db"))


def test_no_unfiltered_folder_listing_in_cloudet():
    """Every glob / iterdir / listdir / scandir / walk / copytree in cloudet goes through osfiles."""
    import re

    root = Path(__file__).resolve().parents[1] / "cloudet"
    raw = re.compile(r"\.(glob|rglob|iterdir)\(|os\.(listdir|scandir|walk)\(|glob\.glob\(|copytree\(")
    hits = []
    for f in root.rglob("*.py"):
        if f.name == "osfiles.py":
            continue
        for k, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if raw.search(line) and "os-junk-ok" not in line:
                hits.append(f"{f.relative_to(root)}:{k}: {line.strip()}")
    assert hits == []
