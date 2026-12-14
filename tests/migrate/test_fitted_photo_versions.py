import numpy as np
import pytest

from cloudet.data.calculation_values import FITTED_PHOTO_INPUT_VERSION, fitted_photo_input_version
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.input_versions import InputSnapshot, input_versions
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.solutions import record_solution, save_solution
from cloudet.migrate.project_formats import migrate_project


@pytest.fixture
def photo_adjustment(project_root):
    photos = PhotoSet([PhotoPoint("fitted", (0.0, 0.0, 0.0), sigma_mm=1.0)])
    path = save_photogrammetry(project_root, photos)
    document = {"adjustment_id": "measured", "transforms": {"left": np.eye(4).tolist()},
                "photogrammetry": {"points": [{"name": "fitted"}]}}
    return project_root, photos, path, document


def test_uses_archived_observations(photo_adjustment):
    root, photos, path, document = photo_adjustment
    versions = InputSnapshot(root, {path: path.read_bytes()}).observation_versions()
    store_payload(transforms_path(root), TRANSFORMS, {**document, "observation_versions": versions}, root=root)
    save_photogrammetry(root, PhotoSet([PhotoPoint("fitted", (1.0, 0.0, 0.0), sigma_mm=1.0)]))

    migrate_project(root)

    assert load_registration(root)[FITTED_PHOTO_INPUT_VERSION] == fitted_photo_input_version(photos, ("fitted",))


def test_uses_recorded_solution_evidence(photo_adjustment):
    root, photos, _, document = photo_adjustment
    name = "s0001"
    store_payload(transforms_path(root, name), TRANSFORMS, document, root=root)
    save_solution(root, record_solution(name, input_versions(root), adjustment_id=document["adjustment_id"]))

    migrate_project(root)

    assert load_registration(root, name)[FITTED_PHOTO_INPUT_VERSION] == fitted_photo_input_version(photos, ("fitted",))


def test_rejects_other_adjustments(photo_adjustment):
    root, _, _, document = photo_adjustment
    name = "s0001"
    store_payload(transforms_path(root, name), TRANSFORMS, document, root=root)
    save_solution(root, record_solution(name, input_versions(root), adjustment_id="unrelated"))

    migrate_project(root)

    assert FITTED_PHOTO_INPUT_VERSION not in load_registration(root, name)
