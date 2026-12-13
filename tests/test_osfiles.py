"""Files the operating system leaves in a project (exFAT / shared disks) are never read, copied or counted."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.osfiles import glob_files, is_os_junk, list_dir
from tests.support.source_files import python_sources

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


@pytest.mark.parametrize("name", ["scan_5.ply", "plane_001.json", ".groups-new", ".groups-old", "_x.ply",
                                  "a._b.ply", "index.json"])
def test_cloudet_names_are_not_junk(name):
    assert not is_os_junk(name)


@pytest.fixture
def files_with_os_junk(tmp_path):
    (tmp_path / "a.ply").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    _junk(tmp_path, "a.ply", "sub")
    return tmp_path


def test_directory_listing_skips_os_junk(files_with_os_junk):
    assert [path.name for path in list_dir(files_with_os_junk)] == ["a.ply", "sub"]


def test_globbing_skips_os_junk(files_with_os_junk):
    assert [path.name for path in glob_files(files_with_os_junk, "*.ply")] == ["a.ply"]
    assert sorted(path.name for path in glob_files(files_with_os_junk, "*")) == ["a.ply", "sub"]


# --- every place that lists a folder --------------------------------------------------------------


def test_folder_import_skips_appledouble(tmp_path):
    """Adding scans from a folder skips appledouble clouds."""
    from cloudet.data.scan_projects import ply_files_in

    xyz = np.zeros((3, 3), dtype=np.float32)
    for k in (1, 2, 10):
        write_ply_xyz(tmp_path / f"scan_{k}.ply", xyz)
    _junk(tmp_path, "scan_1.ply", "scan_2.ply", "scan_10.ply")
    assert [p.name for p in ply_files_in(tmp_path)] == ["scan_1.ply", "scan_2.ply", "scan_10.ply"]


def _group_doc(gid: int) -> dict:
    return {"plane_id": gid, "files": 2, "fit": {"plane": None}}


def test_group_readers_ignore_junk(tmp_path):
    from cloudet.data.mark_planes.files import scan_plane_docs

    g = tmp_path / "planes"
    g.mkdir()
    name = "plane_001_s1_indices.npy"
    (g / "plane_001.json").write_text(json.dumps({**_group_doc(1), "indices_file": name}))
    np.save(g / name, np.arange(3))
    _junk(g, "plane_001.json", name)
    docs, bad = scan_plane_docs(tmp_path, editable=True)
    assert [d["plane_id"] for d in docs] == [1] and bad == {}


@pytest.fixture
def group_files_with_junk(tmp_path):
    from tests.support.project_records import save_plane

    points = np.zeros((4, 3))
    save_plane(tmp_path, 1, "p1", points=points, indices=np.arange(4), coarse_plane=None, clicked=None)
    group_dir = tmp_path / "planes"
    names = [path.name for path in group_dir.iterdir()]
    _junk(group_dir, *names)
    return group_dir, names, points


def test_group_names_reject_appledouble(group_files_with_junk):
    """Group names reject appledouble entries."""
    from cloudet.data.mark_planes.files import parse_name

    _, names, _ = group_files_with_junk
    assert all(parse_name(f"._{name}") is None for name in names)


def test_saving_a_group_ignores_os_junk(tmp_path, group_files_with_junk):
    from cloudet.data.mark_planes.storage import load_plane_indices
    from tests.support.project_records import save_plane

    group_dir, _, points = group_files_with_junk
    junk = {path.name: path.read_bytes() for path in group_dir.iterdir() if is_os_junk(path)}
    save_plane(tmp_path, 1, "p1", points=points[:2], indices=np.arange(2), coarse_plane=None, clicked=None)
    np.testing.assert_array_equal(load_plane_indices(tmp_path, 1), np.arange(2))
    for name, data in junk.items():
        assert (group_dir / name).read_bytes() == data, name


def test_store_listings_ignore_junk(tmp_path):
    from cloudet.data.mark_planes.files import scan_plane_files

    g = tmp_path / "planes"
    g.mkdir()
    for gid in (1, 2):
        (g / f"plane_{gid:03d}.json").write_text(json.dumps(_group_doc(gid)))
    _junk(g, "plane_001.json", "plane_002.json")
    groups, bad = scan_plane_files(tmp_path)
    assert sorted(x.plane_id for x in groups) == [1, 2] and not bad


def test_single_scan_import_skips_junk(tmp_path):
    """Importing a single scan project does not copy junk."""
    from cloudet.data.scan_projects import import_single_project

    src = tmp_path / "single"
    (src / "planes").mkdir(parents=True)
    (src / "planes" / "plane_001.json").write_text(json.dumps(_group_doc(1)))
    (src / "cache" / "display").mkdir(parents=True)
    (src / "cache" / "display" / "meta.json").write_text("{}")
    _junk(src / "planes", "plane_001.json")
    _junk(src / "cache", "display")
    _junk(src / "cache" / "display", "meta.json")
    dest = import_single_project(tmp_path / "multi", "scan_1", src)
    copied = [p for p in dest.rglob("*") if is_os_junk(p)]
    assert copied == []
    assert (dest / "planes" / "plane_001.json").is_file() and (dest / "cache" / "display" / "meta.json").is_file()


def test_cache_save_keeps_other_files(tmp_path):
    """Display cache save preserves other files."""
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
    for filename in (legacy, foreign.name, ".DS_Store", f"._{legacy}", "Thumbs.db"):
        assert (cache / filename).is_file()


def test_folder_listings_filter_os_files():
    """Every glob / iterdir / listdir / scandir / walk / copytree in cloudet goes through osfiles.

    No unfiltered folder listing in cloudet.
    """
    import re

    root = Path(__file__).resolve().parents[1] / "cloudet"
    raw = re.compile(r"\.(glob|rglob|iterdir)\(|os\.(listdir|scandir|walk)\(|glob\.glob\(|copytree\(")
    hits = []
    for f in python_sources(root):
        if f.name == "osfiles.py":
            continue
        for k, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if raw.search(line) and "os-junk-ok" not in line:
                hits.append(f"{f.relative_to(root)}:{k}: {line.strip()}")
    assert hits == []


def test_source_listing_skips_appledouble(tmp_path):
    """Source enumeration ignores appledouble files."""
    package = tmp_path / "package"
    package.mkdir()
    source = package / "module.py"
    source.write_text("pass")
    (package / "._module.py").write_bytes(b"\x00\x05\x16\x07")

    assert python_sources(tmp_path) == [source]
    assert python_sources(package, "module*.py") == [source]
