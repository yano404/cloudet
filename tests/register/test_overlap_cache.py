from __future__ import annotations

from dataclasses import replace
import json
import os
import shutil
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.block_cache import blocks_dir, has_source_blocks
from cloudet.data.cache_paths import registration_points_paths
from cloudet.data.cloud_identity import cloud_identity
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.overlap_files import OVERLAP_INDEX_STATISTICS
from cloudet.data.scans import Scan, ScanSet, load_scans, resolve_cloud_path, save_scans
from cloudet.data.settings import load_settings, save_settings
from cloudet.core.se3 import apply
from cloudet.register import overlaps as edges_mod
from cloudet.register.results import adjust_project
from cloudet.register.overlaps import edge_freshness
from cloudet.register.overlap_cache import capture_overlap_cloud, prepare_overlap_points, read_overlap_points
from cloudet.register.overlap_review import OverlapGeometry, shared_overlap_faces
from cloudet.register.overlaps import compute_edges, load_edges
from cloudet.data.registration_files import load_transforms, transforms_path
from cloudet.data.formats import EDGES, UnsupportedOverlapSources, encode_payload, store_cache, store_payload
from cloudet.data.records import read_record, record_inputs, write_record
from tests.support.project_records import read_project_json
from tests.support.overlap_testbed import OVERLAP_SETTINGS, TRUE_POSES, overlapping_walls, project


def test_compute_prepares_review_points(project):
    """Computing overlaps prepares review points."""
    root, edges = project
    participating = {scan for pair, edge in edges.records.items() if edge.result is not None for scan in pair}
    assert participating
    assert all(has_source_blocks(root, scan) for scan in participating)


def test_overlap_catalogue_records_each_pair(project):
    _, overlaps = project
    assert sorted(overlaps.records) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert all(record.status == "ok" for record in overlaps.records.values())
    assert set(overlaps.centers) == {"a", "b", "c"}


@pytest.fixture(scope="module")
def adjusted_overlaps(project, tmp_path_factory):
    source, overlaps = project
    root = tmp_path_factory.mktemp("adjusted_overlaps") / "project"
    shutil.copytree(source, root)
    return root, overlaps, adjust_project(root, OVERLAP_SETTINGS)


def test_adjustment_recovers_the_scan_poses(adjusted_overlaps):
    _, _, result = adjusted_overlaps
    assert all(ok for ok, _ in result.edge_status.values())
    probe = np.array([[2100.0, -400.0, 1100.0], [2450.0, -50.0, 1300.0]])
    for scan, transform in result.adjustment.transforms.items():
        errors = np.linalg.norm(apply(transform, probe) - apply(TRUE_POSES[scan], probe), axis=1)
        assert errors.max() < 0.02, scan


def test_saved_transforms_match_adjustment(adjusted_overlaps):
    """Saved transforms match the adjustment."""
    root, _, result = adjusted_overlaps
    saved = load_transforms(root)
    for scan in TRUE_POSES:
        np.testing.assert_allclose(saved[scan], result.adjustment.transforms[scan], atol=1e-8)


def test_adjustment_records_overlap_inputs(adjusted_overlaps):
    """Saved adjustment records its overlap inputs."""
    root, overlaps, _ = adjusted_overlaps
    document = read_project_json(transforms_path(root))
    assert document["params"]["icp_block_mm"] == 50.0
    assert {(edge["source"], edge["target"]) for edge in document["edges"] if edge["used"]} == set(overlaps.records)
    assert document["scans"]["a"]["fixed"] is True


def test_saved_covariance_covers_free_scans(adjusted_overlaps):
    root, _, _ = adjusted_overlaps
    with np.load(root / "registration" / "covariance.npz") as covariance:
        assert set(covariance["scan_ids"]) == {"b", "c"}
        assert covariance["covariance"].shape[0] >= 12


def test_cache_validates_its_inputs(overlap_copy, monkeypatch):
    """Cached edges are reused until a cloud or icp setting changes."""
    root = overlap_copy
    calls = []
    real = edges_mod.pair_icp

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(edges_mod, "pair_icp", counting)

    again = compute_edges(root, replace(OVERLAP_SETTINGS, icp_shared_sigma_mm=0.01, min_blocks=3))
    assert calls == [] and len(again.accepted(OVERLAP_SETTINGS)) == 3

    loaded = load_edges(root)
    r0, r1 = loaded.records[("a", "b")].result, again.records[("a", "b")].result
    np.testing.assert_allclose(r0.information, r1.information)
    np.testing.assert_allclose(r0.shape_information, r1.shape_information)

    st = os.stat(root / "ply" / "c.ply")
    os.utime(root / "ply" / "c.ply", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    compute_edges(root, OVERLAP_SETTINGS)
    assert calls == []  # touched, not changed: the same cloud
    write_ply_xyz(root / "ply" / "c.ply", read_ply_xyz(root / "ply" / "c.ply") + 1e-9)  # changed
    compute_edges(root, OVERLAP_SETTINGS)
    assert len(calls) == 2  # a-c and b-c only

    compute_edges(root, replace(OVERLAP_SETTINGS, icp_block_mm=60.0))
    assert len(calls) == 5
    compute_edges(root, OVERLAP_SETTINGS, force=True)
    assert len(calls) == 8


def test_registration_ignores_junk_files(project, tmp_path):
    """exFAT on macOS: ._<name> beside every file, .DS_Store in every folder.

    Os files in the registration folders change nothing.
    """
    root, _ = project
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    for d in [copy, copy / "ply", copy / "registration", copy / "registration" / "edges"]:
        for f in list(d.iterdir()):
            (d / f"._{f.name}").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 60)
        (d / ".DS_Store").write_bytes(b"Bud1")
    a, b = load_edges(root), load_edges(copy)
    assert sorted(a.records) == sorted(b.records)
    assert all(b.records[p].status == a.records[p].status == "ok" for p in a.records)
    assert [s.id for s in load_scans(copy).scans] == [s.id for s in load_scans(root).scans]
    res = adjust_project(copy, OVERLAP_SETTINGS)
    assert all(ok for ok, _ in res.edge_status.values())


def test_project_move_keeps_overlaps(project, tmp_path, monkeypatch):
    """A relocated project keeps its overlaps even when cloud mtimes change.

    Moving a project preserves its overlaps.
    """
    root, overlaps = project
    copied = tmp_path / "moved"
    shutil.copytree(root, copied)
    for ply in (copied / "ply").glob("*.ply"):
        stamp = ply.stat()
        os.utime(ply, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 7_000_000_000))
    calls = []
    calculate = edges_mod.pair_icp

    def count_calls(*args, **kwargs):
        calls.append(1)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(edges_mod, "pair_icp", count_calls)
    moved = compute_edges(copied, OVERLAP_SETTINGS)
    assert calls == []
    assert sorted(moved.records) == sorted(overlaps.records)


def test_absolute_path_overlap_receipts_are_refused(project, tmp_path):
    root, _ = project
    copy = tmp_path / "path_receipts"
    shutil.copytree(root, copy)  # mtimes kept: the clouds as they were when it was written
    index = copy / "registration" / "edges" / "index.json"
    original_record = read_record(index, EDGES)
    doc = read_project_json(index)
    doc["generation"] = "grid-prior"
    for sid in doc["scans"]:
        ply = (copy / "ply" / f"{sid}.ply").resolve()
        doc["scans"][sid] = {"cloud": str(ply), "size": ply.stat().st_size, "mtime_ns": ply.stat().st_mtime_ns}
    write_record(index, EDGES, encode_payload(EDGES, doc), root=copy, inputs=original_record["inputs"])
    original = index.read_bytes()
    with pytest.raises(UnsupportedOverlapSources, match="unsupported source format"):
        edge_freshness(copy, OVERLAP_SETTINGS)
    assert index.read_bytes() == original
    moved = tmp_path / "moved"
    shutil.copytree(copy, moved)  # the older records name clouds that are not these: unverifiable, not "changed"
    with pytest.raises(UnsupportedOverlapSources, match="unsupported source format"):
        load_edges(moved)
    assert (moved / "registration" / "edges" / "index.json").read_bytes() == original


def test_rejects_too_few_inliers(project):
    """Overlap acceptance rejects too few inliers."""
    _, overlaps = project
    accepted, reason = overlaps.records[("a", "b")].acceptance(replace(OVERLAP_SETTINGS, min_inliers=10**9))
    assert not accepted and "inliers" in reason


def test_block_threshold_can_unlink_scans(project):
    """Adjustment refuses scans unlinked by the block threshold."""
    root, _ = project
    with pytest.raises(ValueError, match="not linked"):
        adjust_project(root, replace(OVERLAP_SETTINGS, min_blocks=10**6), save=False)


def test_shared_noise_raises_rotation_sigma(project):
    """Shared overlap noise increases the rotation uncertainty."""
    root, _ = project
    no_delta = adjust_project(root, replace(OVERLAP_SETTINGS, icp_shared_sigma_mm=0.0, variance_components=False), save=False)
    with_delta = adjust_project(root, replace(OVERLAP_SETTINGS, icp_shared_sigma_mm=0.2, variance_components=False), save=False)
    assert with_delta.adjustment.scans["b"].rotation_std_max_rad > no_delta.adjustment.scans["b"].rotation_std_max_rad


def test_cancelled_run_leaves_stale_edges(overlap_copy):
    """A cancelled (or failed) compute_edges leaves pairs to compute: the edges are not fresh.

    Edges left after a cancelled run are stale.
    """
    root = overlap_copy
    assert not edge_freshness(root, OVERLAP_SETTINGS).stale
    write_ply_xyz(root / "ply" / "b.ply", read_ply_xyz(root / "ply" / "b.ply") + 1e-9)
    assert edge_freshness(root, OVERLAP_SETTINGS).stale_scans == ["b"]
    compute_edges(root, OVERLAP_SETTINGS, cancelled=lambda: True)  # stopped before any pair
    f = edge_freshness(root, OVERLAP_SETTINGS)
    assert f.stale and sorted(f.todo) == [("a", "b"), ("b", "c")]
    compute_edges(root, OVERLAP_SETTINGS)
    assert not edge_freshness(root, OVERLAP_SETTINGS).stale


def test_no_overlap_pairs_are_recorded(tmp_path):
    rng = np.random.default_rng(2)
    w = overlapping_walls(rng, 20000)
    write_ply_xyz(tmp_path / "a.ply", w)
    write_ply_xyz(tmp_path / "b.ply", w + 5000.0)
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")]))
    edges = compute_edges(tmp_path, OVERLAP_SETTINGS)
    rec = edges.records[("a", "b")]
    assert rec.status == "no_overlap" and rec.result is None
    assert rec.acceptance(OVERLAP_SETTINGS) == (False, "no overlap")
    row, = edges_mod.read_index(tmp_path)["pairs"]
    assert not OVERLAP_INDEX_STATISTICS & row.keys()


@pytest.fixture
def overlap_copy(project, tmp_path):
    root = tmp_path / "project"
    shutil.copytree(project[0], root)
    return root


def test_compute_replaces_a_damaged_overlap(overlap_copy):
    root = overlap_copy
    cached = load_edges(root).records[("a", "b")].result_file
    cached.write_bytes(b"invalid")
    assert edge_freshness(root, OVERLAP_SETTINGS).todo == [("a", "b")]
    result = compute_edges(root, OVERLAP_SETTINGS)
    assert result.records[("a", "b")].result is not None
    assert load_edges(root).records[("a", "b")].result is not None


def test_rebuild_recomputes_only_the_old_pair(overlap_copy, monkeypatch):
    root = overlap_copy
    original = load_edges(root).records
    path = root / "registration" / "edges" / "index.json"
    document = read_record(path, EDGES)
    row = next(row for row in document["body"]["pairs"] if (row["source"], row["target"]) == ("a", "b"))
    result = original["a", "b"].result
    row.update(n_inliers=result.n_inliers, n_blocks=result.n_blocks,
               rmse_mm=round(result.rmse_mm, 6), fitness=round(result.fitness, 6))
    store_payload(path, EDGES, document["body"], root=root, inputs=document["inputs"])
    before = {pair: record.result_file.read_bytes() for pair, record in original.items() if pair != ("a", "b")}
    old_index = path.read_bytes()
    before_rebuild = load_edges(root).records
    assert not before_rebuild["a", "b"].attachment_valid
    assert all(before_rebuild[pair].attachment_valid for pair in before)
    assert path.read_bytes() == old_index
    calls = []
    icp = edges_mod.pair_icp

    def track_icp(*args, **kwargs):
        calls.append(True)
        return icp(*args, **kwargs)

    monkeypatch.setattr(edges_mod, "pair_icp", track_icp)
    assert edge_freshness(root, OVERLAP_SETTINGS).todo == [("a", "b")]
    rebuilt = compute_edges(root, OVERLAP_SETTINGS)
    assert calls == [True] and all(record.status == "ok" for record in rebuilt.records.values())
    assert all(rebuilt.records[pair].result_file.read_bytes() == contents for pair, contents in before.items())
    assert all(not OVERLAP_INDEX_STATISTICS & row.keys() for row in edges_mod.read_index(root)["pairs"])


def test_pair_filenames_are_unambiguous(project):
    source, _ = project
    root = source.parent / "delimiter_pairs"
    names = ("a", "b__c", "a__b", "c")
    path = str(source / "ply" / "a.ply")
    scans = ScanSet([Scan(name, path, fixed=(name == "a")) for name in names])
    save_scans(root, scans)
    compute_edges(root, OVERLAP_SETTINGS)
    pairs = load_edges(root).records
    first, second = (pairs[key] for key in (("a", "b__c"), ("a__b", "c")))
    assert first.result_file is not None and second.result_file is not None
    assert first.result_file != second.result_file


def test_reconsiders_old_negative_pair(adjusted_overlaps):
    root, _, _ = adjusted_overlaps
    index_path = root / "registration" / "edges" / "index.json"
    original = index_path.read_bytes()
    prior = load_edges(root).records[("a", "b")].result_file
    prior_contents = prior.read_bytes()
    doc = edges_mod.read_index(root)
    doc["generation"] = "old"
    for row in doc["pairs"]:
        if (row["source"], row["target"]) == ("a", "b"):
            row.update(status="no_overlap", overlap_points=0)
    try:
        store_payload(index_path, EDGES, doc, root=root, inputs=read_record(index_path, EDGES)["inputs"])
        freshness = edge_freshness(root, OVERLAP_SETTINGS)
        assert freshness.unverified_generation
        assert len(freshness.todo) == len(doc["pairs"])
        assert compute_edges(root, OVERLAP_SETTINGS).records[("a", "b")].status == "ok"
    finally:
        prior.write_bytes(prior_contents)
        index_path.write_bytes(original)


def test_cancel_keeps_prior_index(adjusted_overlaps):
    root, _, _ = adjusted_overlaps
    path = root / "registration" / "edges" / "index.json"
    original = path.read_bytes()
    current = edges_mod.read_index(root)
    current["generation"] = "prior"
    try:
        store_payload(path, EDGES, current, root=root, inputs=read_record(path, EDGES)["inputs"])
        prior = path.read_bytes()
        rows = compute_edges(root, OVERLAP_SETTINGS, cancelled=lambda: True)
        assert len(rows.records) == len(current["pairs"])
        assert path.read_bytes() == prior
    finally:
        path.write_bytes(original)


@pytest.fixture(params=["force", "change settings"])
def paused_pair(overlap_copy, request, monkeypatch):
    root = overlap_copy
    previous = load_edges(root, required_for=OVERLAP_SETTINGS)
    index = root / "registration" / "edges" / "index.json"
    files = {path: path.read_bytes() for path in [index, *(row.result_file for row in previous.records.values())]}
    forced = request.param == "force"
    params = OVERLAP_SETTINGS if forced else replace(OVERLAP_SETTINGS, icp_block_mm=60.0)
    icp = edges_mod.pair_icp
    calls = []

    def count_pair(*args, **kwargs):
        calls.append(1)
        return icp(*args, **kwargs)

    monkeypatch.setattr(edges_mod, "pair_icp", count_pair)
    compute_edges(root, params, force=forced, cancelled=lambda: bool(calls))
    return root, params, calls, files


def test_paused_run_keeps_published_pairs(paused_pair):
    root, _, calls, files = paused_pair

    assert len(calls) == 1
    assert all(path.read_bytes() == contents for path, contents in files.items())
    assert len(load_edges(root, required_for=OVERLAP_SETTINGS).records) == 3


def test_resume_reuses_finished_pair(paused_pair):
    root, params, calls, _ = paused_pair
    pending = root / "registration" / "edges" / "pending"
    index = pending / "index.json"
    row, = read_record(index, EDGES)["body"]["pairs"]
    assert not OVERLAP_INDEX_STATISTICS & row.keys()
    finished, = pending.glob("pair-*.npz")
    before = finished.read_bytes()
    assert edge_freshness(root, params).todo == [("a", "c"), ("b", "c")]

    compute_edges(root, params)

    assert len(calls) == 3
    assert len(load_edges(root, required_for=params).records) == 3
    saved = read_record(pending.parent / "index.json", EDGES)
    assert all(not OVERLAP_INDEX_STATISTICS & row.keys() for row in saved["body"]["pairs"])
    assert (pending.parent / finished.name).read_bytes() == before


def test_resume_recomputes_pair_if_only_its_old_attachment_is_recorded(paused_pair):
    root, params, calls, published = paused_pair
    pending = root / "registration" / "edges" / "pending"
    index = pending / "index.json"
    body = read_record(index, EDGES)["body"]
    finished, = pending.glob("pair-*.npz")
    old = finished.with_name("a__b.npz")
    finished.rename(old)
    original = old.read_bytes()
    write_record(index, EDGES, body, root=root, inputs=record_inputs(root, {old: original}))

    assert edge_freshness(root, params).todo == [("a", "b"), ("a", "c"), ("b", "c")]
    assert all(path.read_bytes() == contents for path, contents in published.items())
    rebuilt = compute_edges(root, params)
    assert len(calls) == 4 and len(rebuilt.records) == 3
    assert rebuilt.records[("a", "b")].result_file == pending.parent / finished.name
    assert old.read_bytes() == original


def test_index_rejects_switched_file(adjusted_overlaps):
    root, _, _ = adjusted_overlaps
    pairs = load_edges(root).records
    first, second = (pairs[key].result_file for key in (("a", "b"), ("a", "c")))
    original = first.read_bytes()
    try:
        first.write_bytes(second.read_bytes())
        assert load_edges(root).records[("a", "b")].result is None
    finally:
        first.write_bytes(original)


@pytest.mark.parametrize("points", [None, b"", np.empty((0, 3)), np.array([[0.0, 0.0, np.nan]])])
def test_reuse_restores_display_points(overlap_copy, points):
    cached, _ = registration_points_paths(overlap_copy, "a", OVERLAP_SETTINGS.voxel_mm)
    original_points = cached.read_bytes()
    original_index = edges_mod.read_index(overlap_copy)
    if points is None:
        cached.unlink()
    elif isinstance(points, bytes):
        cached.write_bytes(points)
    else:
        np.save(cached, points)

    compute_edges(overlap_copy, OVERLAP_SETTINGS)

    assert cached.read_bytes() == original_points
    assert edges_mod.read_index(overlap_copy) == original_index


def test_reports_truncated_cloud(overlap_copy):
    scan = load_scans(overlap_copy).get("b")
    source = resolve_cloud_path(overlap_copy, scan)
    header = source.read_bytes().partition(b"end_header\n")[0] + b"end_header\n"
    source.write_bytes(header)

    available = read_overlap_points(overlap_copy, scan, OVERLAP_SETTINGS.voxel_mm)

    assert available.problem == "The point cloud for b could not be read."
    assert not available.needs_compute


def test_faces_follow_the_open_project(overlap_copy):
    scans = ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply", fixed=True)])
    x, y = np.meshgrid(np.arange(-35, 36) * 5.0, np.arange(-35, 36) * 5.0)
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]

    def write_clouds(root, offset):
        root.mkdir()
        for scan in scans:
            path = root / scan.cloud
            shifted = points + (offset, 0, 0)
            write_ply_xyz(path, shifted)
            npy, meta = registration_points_paths(root, scan.id, OVERLAP_SETTINGS.voxel_mm)
            npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy, shifted)
            store_cache(meta, "register_points", 1, cloud_identity(path))
        return root

    geometry = OverlapGeometry("a", "b", np.eye(4))
    cached = {}
    first = shared_overlap_faces(write_clouds(overlap_copy / "west", 0.0), OVERLAP_SETTINGS, scans, geometry, cached)
    second = shared_overlap_faces(write_clouds(overlap_copy / "east", 7000.0), OVERLAP_SETTINGS, scans, geometry, cached)

    assert np.median(second.found.points[:, 0]) - np.median(first.found.points[:, 0]) == pytest.approx(7000.0)

def test_computing_preserves_the_steps(overlap_copy):
    save_settings(overlap_copy, replace(load_settings(overlap_copy), registration=OVERLAP_SETTINGS))
    before = read_operation_history(overlap_copy)
    compute_edges(overlap_copy, OVERLAP_SETTINGS, force=True)

    assert read_operation_history(overlap_copy) == before


def test_ready_index_is_reused_without_write(overlap_copy):
    index = overlap_copy / "registration" / "edges" / "index.json"
    before = index.read_bytes()
    history = read_operation_history(overlap_copy)

    compute_edges(overlap_copy, OVERLAP_SETTINGS)

    assert index.read_bytes() == before
    assert read_operation_history(overlap_copy) == history


def test_rebuilds_missing_review_blocks(overlap_copy, tmp_path):
    blocks = blocks_dir(overlap_copy, "a")
    assert blocks.is_dir() and has_source_blocks(overlap_copy, "a")
    blocks.rename(tmp_path / "original_review_blocks")
    assert not blocks.exists() and not has_source_blocks(overlap_copy, "a")

    compute_edges(overlap_copy, OVERLAP_SETTINGS)

    assert blocks.is_dir() and has_source_blocks(overlap_copy, "a")


def test_missing_index_needs_no_hash(tmp_path, monkeypatch):
    project_root = tmp_path
    save_scans(project_root, ScanSet([Scan("a", "a.ply"), Scan("b", "b.ply")]))

    def refuse_hash(*_args, **_kwargs):
        pytest.fail("a missing index needs no source identities")

    monkeypatch.setattr(edges_mod, "scan_cloud_identity", refuse_hash)

    assert edge_freshness(project_root).todo == [("a", "b")]


def test_source_change_discards_work(overlap_copy):
    root = overlap_copy
    save_settings(root, replace(load_settings(root), registration=OVERLAP_SETTINGS))
    path = root / "ply" / "a.ply"
    original = path.read_bytes()
    points = read_ply_xyz(path)
    cached, metadata = registration_points_paths(root, "a", OVERLAP_SETTINGS.voxel_mm)
    expected = (cached.read_bytes(), metadata.read_bytes())
    history = read_operation_history(root)

    def move_cloud(message, _fraction):
        if message == "reading a":
            write_ply_xyz(path, points + [7000.0, 0.0, 0.0])

    with pytest.raises(CalculationRefused, match="point file for a changed"):
        compute_edges(root, OVERLAP_SETTINGS, force=True, progress=move_cloud)
    assert read_operation_history(root) == history
    assert (cached.read_bytes(), metadata.read_bytes()) == expected

    path.write_bytes(original)
    result = compute_edges(root, OVERLAP_SETTINGS)
    assert np.linalg.norm(result.centers["a"] - points.mean(axis=0)) < 100.0



def test_overlap_points_rebuilds_a_flat_cache(tmp_path):
    cloud = tmp_path / "a.ply"
    points = np.array([[0., 0., 0.], [3.2, 2.1, 5.3], [7.1, 4., 6.]])
    write_ply_xyz(cloud, points)
    scan = Scan("a", cloud.name)
    source = capture_overlap_cloud(tmp_path, scan)
    array, header = registration_points_paths(tmp_path, scan.id, 0.0)
    np.save(array, points + 1000)
    header.write_text(json.dumps(source.identity))
    before = tuple(item.read_bytes() for item in (cloud, array, header))

    stale = read_overlap_points(tmp_path, scan, 0.0)
    assert stale.points is None and stale.needs_compute
    assert tuple(item.read_bytes() for item in (cloud, array, header)) == before

    np.testing.assert_array_equal(prepare_overlap_points(tmp_path, scan, 0.0, source), points)
    np.testing.assert_array_equal(read_overlap_points(tmp_path, scan, 0.0).points, points)
    assert cloud.read_bytes() == before[0]
