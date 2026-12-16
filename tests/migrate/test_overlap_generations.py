import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.cloud_identity import cloud_identity
from cloudet.data.formats import EDGES, TRANSFORMS, load_payload, store_payload
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.overlap_files import (
    IcpResult, OVERLAP_CONVERSION_SOURCE, RETAINED_OVERLAP_INDEX_PREFIX, overlap_generation_ready, write_overlap_result,
)
from cloudet.data.records import conversion_backup_path, conversion_origin, read_record, record_inputs, write_record
from cloudet.data.registration_files import edges_dir, load_registration, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.migrate.project_formats import migrate_project
from cloudet.migrate.record_conversion import load_conversion_payload
from cloudet.register.overlaps import compute_edges, edge_freshness, overlap_conditions
from cloudet.data.settings import RegistrationParams
from tests.support.project_records import write_project_record


@pytest.fixture(params=("content", "absolute-path", "linked-cloud"))
def saved_pair(project_root, request):
    root = project_root
    points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    clouds = {}
    for scan_id in ("left", "right"):
        cloud = root / f"{scan_id}.ply"
        if request.param == "linked-cloud":
            source = cloud.with_name(f"{scan_id}-source.ply")
            write_ply_xyz(source, points)
            cloud.symlink_to(source.name)
        else:
            write_ply_xyz(cloud, points)
        if request.param != "content":
            stat = cloud.stat()
            clouds[scan_id] = {"cloud": str(cloud.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        else:
            clouds[scan_id] = cloud_identity(cloud, write_memo=False)
    save_scans(root, ScanSet([Scan(scan_id, f"{scan_id}.ply") for scan_id in clouds]))
    folder = edges_dir(root)
    folder.mkdir(parents=True)
    result = folder / "left__right.npz"
    write_overlap_result(result, IcpResult(np.eye(4), np.eye(6), (0.0, 0.0, 0.0), 4000, 3500, 3100,
                                          0.02, 0.03, 0.8, n_blocks=12))
    document = {
        "generation": "saved-pairs", "scans": clouds, "params": overlap_conditions(RegistrationParams()),
        "centers": {scan_id: points.mean(axis=0).tolist() for scan_id in clouds},
        "pairs": [{"source": "left", "target": "right", "status": "ok", "overlap_points": 3800,
                   "n_inliers": 3500, "n_blocks": 12, "rmse_mm": 0.02, "fitness": 0.8}],
    }
    path = write_project_record(folder / "index.json", EDGES, document)
    return root, path, result


def test_retains_verified_pairs(saved_pair):
    root, index, _ = saved_pair
    previous = load_conversion_payload(index, EDGES)

    migrate_project(root)

    current = load_payload(index, EDGES)
    assert overlap_generation_ready(current)
    assert {**current, "generation": previous["generation"], "scans": previous["scans"]} == previous
    assert current["scans"] == {scan: cloud_identity(root / f"{scan}.ply", write_memo=False) for scan in previous["scans"]}


def test_keeps_original_bytes(saved_pair):
    root, index, attachment = saved_pair
    original = index.read_bytes()
    result = attachment.read_bytes()

    migrate_project(root)

    assert conversion_backup_path(index, original).read_bytes() == original
    assert attachment.read_bytes() == result


def test_reuses_converted_pair(saved_pair):
    root, index, _ = saved_pair
    migrate_project(root)
    converted = index.read_bytes()

    assert edge_freshness(root).todo == []
    compute_edges(root)

    assert index.read_bytes() == converted


def test_refuses_changed_source(saved_pair):
    root, index, _ = saved_pair
    original = index.read_bytes()
    write_ply_xyz(root / "left.ply", np.array([[10.0, 20.0, 30.0]]))
    warnings = []

    migrate_project(root, warn=warnings.append)

    assert index.read_bytes() == original
    assert "point file for left differs" in warnings[0]


def test_refuses_missing_attachment(saved_pair):
    root, index, attachment = saved_pair
    original = index.read_bytes()
    attachment.unlink()

    migrate_project(root)

    assert index.read_bytes() == original


@pytest.fixture
def saved_observations(saved_pair):
    root, index, attachment = saved_pair
    records = {path: path.read_bytes() for path in (index, attachment)}
    earlier = read_record(index, EDGES)["body"]
    if any("cloud" in source for source in earlier["scans"].values()):
        original = records[index]
        conversion_backup_path(index, original).write_bytes(original)
        converted = {**earlier, "generation": RETAINED_OVERLAP_INDEX_PREFIX + "source"}
        origin = conversion_origin(OVERLAP_CONVERSION_SOURCE, index, converted, original)
        write_record(index, EDGES, converted, root=root, inputs=(origin,))
    store_payload(transforms_path(root), TRANSFORMS, {"adjustment_id": "saved", "transforms": {"left": np.eye(4).tolist()}}, root=root,
                  inputs=record_inputs(root, records))
    return root, records


def test_preserves_saved_observations(saved_observations):
    root, originals = saved_observations

    migrate_project(root)

    current = InputSnapshot(root, {path: path.read_bytes() for path in originals})
    current.require_observations(load_registration(root)["observation_versions"])


def test_keeps_a_changed_input_unverified(saved_observations):
    root, originals = saved_observations
    attachment = next(path for path in originals if path.suffix == ".npz")
    with attachment.open("ab") as handle:
        handle.write(b"changed after Adjust")

    migrate_project(root)

    current = InputSnapshot(root, {path: path.read_bytes() for path in originals})
    with pytest.raises(ValueError, match="saved overlaps|cloudet migrate"):
        current.require_observations(load_registration(root)["observation_versions"])
