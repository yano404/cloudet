"""Small measured projects with known source rows."""

import os
from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.block_cache import prepare_source_blocks
from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.solutions import record_solution, save_solution
from cloudet.data.survey.editable_recipe import available_geometry
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from tests.support.project_records import save_plane


def picked_project(root, *, with_photo=False):
    """Put one planar Pick over a five-by-five array of well-supported blocks."""
    rng = np.random.default_rng(100)
    centers = [(60 * row, 60 * col) for row in range(-2, 3) for col in range(-2, 3)]
    xyz = np.vstack([np.c_[rng.uniform(-8., 8., (100, 2)) + xy,
                           rng.normal(0.0, 0.03, 100) + rng.normal(0.0, 0.04)] for xy in centers])
    write_ply_xyz(root / "sample.ply", xyz)
    save_scans(root, ScanSet([Scan("scan", "sample.ply")]))
    face = Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(len(xyz)))])
    if with_photo:
        face.photo = _photo_face(root)
        back = Face("back", "Back", photo=("ZBOXB1",))
        save_objects(root, Objects(objects=[Obj("box", "Box", faces=[face, back])]))
    else:
        save_objects(root, Objects(unassigned=[face]))


def _photo_face(root):
    positions = ((-90., -90., 0.06), (90., -90., 0.05), (90., 90., 0.12), (-90., 90., 0.04))
    points = [PhotoPoint(f"ZBOXU{index}", xyz, sigma_mm=0.025) for index, xyz in enumerate(positions, 1)]
    # A point on the opposite side lets the solver determine the sticker thickness direction.
    save_photogrammetry(root, PhotoSet([*points, PhotoPoint("ZBOXB1", (0., 0., -60.))]))
    registration = {
        "adjustment_id": "with_photo", "reference": {"kind": "photogrammetry"}, "converged": True,
        "transforms": {"scan": np.eye(4).tolist()}, "scans": {"scan": {"fixed": True}},
        "photogrammetry": {"similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.], "scale": 1.}},
    }
    store_payload(transforms_path(root), TRANSFORMS, registration, root=root)
    np.savez(covariance_path(root), covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int), adjustment_id="with_photo")
    return tuple(point.name for point in points)


def opposing_faces_project(root):
    """Assign two opposing, slightly rough faces to the same object and scan."""
    picked_project(root)
    source_path = root / "sample.ply"
    xyz = read_ply_xyz(source_path)[:, [2, 0, 1]]
    write_ply_xyz(source_path, np.vstack((xyz - (15, 0, 0), xyz + (15, 0, 0))))
    faces = [Face(identity, label, direction=direction,
                  sources=[Source("pick", "scan", region=np.arange(len(xyz)) + index * len(xyz))])
             for index, (identity, label, direction) in enumerate((("left", "Left", "L"), ("right", "Right", "R")))]
    save_objects(root, Objects(objects=[Obj("housing", "Housing", faces=faces)]))


@pytest.fixture
def fitted_survey(tmp_path):
    """Provide the measured opposing faces and their stable geometry choices."""
    opposing_faces_project(tmp_path)
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    choices = {choice.identity: choice for choice in available_geometry(record, {})}
    return tmp_path, record, choices


def attach_coincident_mark(root):
    """Assign a Mark plane covering exactly the original Pick's vertices."""
    objects = load_objects(root)
    face = objects.face("front")
    source = face.sources[0]
    indices = source.region
    points = read_ply_xyz(root / "sample.ply")
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "inlier_source": indices}}
    save_plane(scan_dir(root, source.scan), 1, "Same region", points[indices], indices, None, None, fit_summary=fit)
    face.sources.append(Source("mark", source.scan, 1))
    save_objects(root, objects)


def fixed_adjustment(root, identity, *, name="", height=0., translations=None):
    """Save a pose with a known translation and matching covariance identity."""
    placements = {}
    for scan, shift in (translations or {"scan": (0., 0., height)}).items():
        pose = np.eye(4)
        pose[:3, 3] = shift
        placements[scan] = pose.tolist()
    registration = {"adjustment_id": identity, "reference": {"kind": "scan", "scan": "scan"},
                    "transforms": placements, "scans": {scan: {"fixed": True} for scan in placements}, "converged": True}
    transforms = transforms_path(root, name)
    store_payload(transforms, TRANSFORMS, registration, root=root)
    np.savez(covariance_path(root, name), covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int), adjustment_id=identity)
    if name:
        save_solution(root, record_solution(name, {}, adjustment_id=identity, transforms=transforms.name))


def opposing_scans_project(root):
    """Place opposite faces in separate scans with two different adjustments."""
    opposing_faces_project(root)
    objects = load_objects(root)
    first, second = objects.face("left"), objects.face("right")
    cloud = read_ply_xyz(root / "sample.ply")
    first_source, second_source = first.sources[0], second.sources[0]
    write_ply_xyz(root / "left.ply", cloud[first_source.region])
    write_ply_xyz(root / "right.ply", cloud[second_source.region])
    save_scans(root, ScanSet([Scan("scan", "left.ply", fixed=True), Scan("other", "right.ply", fixed=True)]))
    second.sources = [replace(second_source, scan="other", region=np.arange(len(second_source.region)))]
    save_objects(root, objects)
    fixed_adjustment(root, "first", name="s0001", translations={"scan": (0, 0, 0), "other": (0, 0, 0)})
    fixed_adjustment(root, "second", name="s0002", translations={"scan": (0, 0, 0), "other": (1, 0, 0)})


def placed_scan_project(root):
    """Write two dense patches of the same plane with a common registered frame."""
    grid = np.arange(-100., 101.)
    uu, vv = np.meshgrid(grid, grid)
    points = np.c_[uu.ravel(), vv.ravel(), np.sin(uu.ravel()) * .03]
    display = {"first": points, "second": points + (30., 0., 0.)}
    scans = ScanSet([Scan(name, f"{name}.ply", fixed=True) for name in display])
    for scan in scans:
        path = root / scan.cloud
        write_ply_xyz(path, display[scan.id])
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
        prepare_source_blocks(root, scan.id, path)
    save_scans(root, scans)
    registration = {
        "adjustment_id": "placed", "reference": {"kind": "scan", "scan": "first"},
        "converged": True, "transforms": {scan.id: np.eye(4).tolist() for scan in scans},
        "scans": {scan.id: {"fixed": True} for scan in scans},
    }
    store_payload(transforms_path(root), TRANSFORMS, registration, root=root)
    np.savez(covariance_path(root), covariance=np.zeros((0, 0)), origin=np.zeros(3),
             scan_ids=np.array([], dtype=str), scan_columns=np.array([], dtype=int), adjustment_id="placed")
    return display


def photogrammetry_search_project(root):
    """Give a marked object three non-collinear photo points over two dense scans."""
    placed_scan_project(root)
    names = ("P1", "P2", "P3", "P4")
    photos = [PhotoPoint(name, xyz) for name, xyz in zip(
        names, ((-45., -45., .28), (45., -45., .28), (45., 45., .28), (-45., 45., .28)))]
    save_photogrammetry(root, PhotoSet(photos))
    path = transforms_path(root)
    registration = load_payload(path, TRANSFORMS)
    registration["reference"] = {"kind": "photogrammetry"}
    registration["photogrammetry"] = {
        "similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.], "scale": 1.0},
    }
    store_payload(path, TRANSFORMS, registration, root=root)
    save_objects(root, Objects([Obj("fixture", "Fixture", faces=[Face("top", "Top", photo=names)])]))
