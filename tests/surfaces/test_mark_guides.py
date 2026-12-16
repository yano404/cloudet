"""Use the saved plane's point files when displaying its outline."""

from pathlib import Path

import numpy as np
import pytest

from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.catalogue import saved_mark_planes
from cloudet.data.mark_planes.files import commit_planes
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.surfaces import mark_guides
from cloudet.surfaces.mark_guides import MarkGuideCache
from tests.support.project_records import save_plane


def save_square(folder, width):
    """Store four corners and a fit with the same plane ID and name."""
    points = np.array([(x, y, 0.) for x, y in ((0, 0), (width, 0), (width, width), (0, width))])
    fit = {"plane": {"normal": [0, 0, 1], "d": 0}, "circles": []}
    save_plane(folder, 1, "Plane", points, np.arange(len(points)), None, None, fit_summary=fit)


@pytest.fixture
def saved_square(tmp_path):
    """Prepare the same project and plane for each independent edit."""
    scans = ScanSet([Scan("scan", "scan.ply", fixed=True)])
    save_scans(tmp_path, scans)
    folder = scan_dir(tmp_path, "scan")
    save_square(folder, 10)
    return tmp_path, scans, folder


def test_restored_plane_reads_current_points(saved_square):
    """Replacing a deleted plane can reuse both attachment names."""
    root, scans, folder = saved_square
    cache = MarkGuideCache()
    transforms = {"scan": np.eye(4)}
    original = saved_mark_planes(root, scans)
    cache.place_guides(original, transforms)

    commit_planes(folder, lambda _stager: None, replaced={1})
    save_square(folder, 70)
    restored = saved_mark_planes(root, scans)
    assert original[0].record.ply == restored[0].record.ply

    guide, = cache.place_guides(restored, transforms)
    assert np.ptp(guide.outline[:, 0]) == 70


def test_ignores_replaced_attachment(saved_square, monkeypatch):
    """A save can remove an earlier attachment while the outline is being read."""
    root, scans, folder = saved_square
    original = saved_mark_planes(root, scans)
    sample_rows = mark_guides.read_ply_xyz_rows

    def replace_during_read(path, rows):
        save_square(folder, 40)
        return sample_rows(path, rows)

    monkeypatch.setattr(mark_guides, "read_ply_xyz_rows", replace_during_read)
    assert MarkGuideCache().place_guides(original, {"scan": np.eye(4)}) == ()


def test_outline_reuses_the_checked_count_to_select_rows(saved_square, monkeypatch):
    root, scans, _ = saved_square
    saved, = saved_mark_planes(root, scans)
    original_open = Path.open
    sample_rows = mark_guides.read_ply_xyz_rows
    sampled = []

    def open_other_files(path, *args, **kwargs):
        assert path != saved.record.indices
        return original_open(path, *args, **kwargs)

    def sample(path, rows):
        sampled.extend(rows.tolist())
        return sample_rows(path, rows)

    def unexpected_array_read(*args, **kwargs):
        pytest.fail("The outline reread the verified point index file.")

    monkeypatch.setattr(Path, "open", open_other_files)
    monkeypatch.setattr(mark_guides.np, "load", unexpected_array_read)
    monkeypatch.setattr(mark_guides, "MAX_OUTLINE_SAMPLES", 3)
    monkeypatch.setattr(mark_guides, "read_ply_xyz_rows", sample)

    guide, = MarkGuideCache().place_guides((saved,), {"scan": np.eye(4)})
    assert saved.record.index_count == 4
    assert sampled == [0, 1, 3]
    assert np.ptp(guide.outline[:, 0]) == 10
