"""Recover an interrupted Mark conversion without discarding either generation."""

import subprocess
import sys

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.files import file_digest
from cloudet.data.formats import MARK_PLANE, load_payload, store_payload
from cloudet.data.mark_planes.availability import old_mark_work
from cloudet.data.mark_planes.files import commit_planes, scan_plane_files
from cloudet.data.project_updates import recover_project_update
from cloudet.migrate.mark_plane_conversion import convert_mark_planes
from cloudet.migrate.previous_mark_records import MARK_CONVERSION_INDEX
from tests.migrate.test_mark_plane_conversion import previous_project



@pytest.fixture
def restored_group_folder(previous_project):
    root, scan = previous_project
    convert_mark_planes(root)
    groups = scan / "groups"
    archived = root / ".before-mark-plane-conversion" / groups.relative_to(root)
    archived.replace(groups)
    return root, scan, groups, archived


def test_finishing_archives_only_old_folder(restored_group_folder):
    """Finishing an earlier conversion moves only the old folder."""
    root, scan, groups, archived = restored_group_folder
    originals = {path: path.read_bytes() for path in (scan / "planes").iterdir()}
    report = (root / MARK_CONVERSION_INDEX).read_bytes()

    assert convert_mark_planes(root) == ()

    assert archived.is_dir()
    assert not groups.exists()
    assert all(path.read_bytes() == contents for path, contents in originals.items())
    assert (root / MARK_CONVERSION_INDEX).read_bytes() == report



def test_partial_conversion_cannot_archive(restored_group_folder):
    """A report and one of several planes cannot archive the old records."""
    root, scan, groups, _ = restored_group_folder
    commit_planes(scan, lambda _staging: None, replaced={1, 2})
    originals = {path.name: file_digest(path) for path in groups.iterdir()}

    with pytest.raises(ValueError, match="cannot verify every previous fit"):
        convert_mark_planes(root)

    assert {path.name: file_digest(path) for path in groups.iterdir()} == originals
    assert old_mark_work(root)


@pytest.mark.parametrize("changed_part", ["points", "fit", "vertex numbers"])
def test_changed_plane_keeps_groups(restored_group_folder, changed_part):
    """All files of a converted plane must match the planned conversion."""
    root, scan, groups, archived = restored_group_folder
    directory = scan / "planes"
    path = directory / "plane_000.json"
    record = load_payload(path, MARK_PLANE)
    if changed_part == "points":
        attachment = directory / record["ply_file"]
        write_ply_xyz(attachment, read_ply_xyz(attachment) + [0., 0., 30.])
    elif changed_part == "fit":
        record["fit"]["plane"]["d"] += 30.0
        store_payload(path, MARK_PLANE, record, root=root)
    else:
        attachment = directory / record["indices_file"]
        np.save(attachment, np.load(attachment) + 1)
    previous = {path: file_digest(path) for folder in (groups, directory) for path in folder.iterdir()}

    with pytest.raises(ValueError, match="cannot verify every previous fit"):
        convert_mark_planes(root)

    assert not archived.exists()
    assert all(file_digest(path) == digest for path, digest in previous.items())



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

