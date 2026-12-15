"""Verify the observations that contribute to a fitted photo frame."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.calculation_values import FITTED_PHOTO_INPUT_VERSION
from cloudet.data.formats import TRANSFORMS
from cloudet.data.object_faces import Face, Obj
from cloudet.data.object_storage import save_objects
from cloudet.data.objects import Objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_path, save_photogrammetry
from cloudet.data.records import previous_record_path, read_record, write_record
from cloudet.data.registration_files import transforms_path
from cloudet.measure.measure_survey import measure_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.migrate.project_formats import migrate_project
from cloudet.register.results import adjust_project
from tests.support.reference_testbed import HELD, saved_reference_project


@pytest.fixture
def adjusted_photo_survey(tmp_path):
    survey = tmp_path
    saved_reference_project(survey)
    adjust_project(survey, replace(HELD, reference="photogrammetry"))
    save_objects(survey, Objects(objects=[Obj("frame", "Frame", faces=[Face("front", "Front", photo=("P00", "P01", "P02"))])]))
    return survey


def test_moved_photo_requires_adjustment(adjusted_photo_survey):
    survey = adjusted_photo_survey
    photos = load_photogrammetry(survey)
    moved = PhotoPoint("P00", tuple(np.asarray(photos.points[0].xyz) + [6., 0., 0.]), sigma_mm=3.)
    save_photogrammetry(survey, PhotoSet([moved, *photos.points[1:]], photos.sigma_mm))
    with pytest.raises(InvalidMeasurement, match="Photo observations used by this adjustment changed"):
        measure_survey(survey)


def test_added_photo_keeps_fitted_points(adjusted_photo_survey):
    survey = adjusted_photo_survey
    previous, = measure_survey(survey).faces
    photos = load_photogrammetry(survey)
    extra = PhotoPoint("Extra", (20.0, 25.0, 30.0), sigma_mm=1.0)
    save_photogrammetry(survey, PhotoSet([*photos.points, extra], photos.sigma_mm))
    previous_record_path(photogrammetry_path(survey)).unlink()

    current, = measure_survey(survey).faces

    np.testing.assert_array_equal(current.value, previous.value)


def test_conversion_restores_photo_evidence(adjusted_photo_survey):
    survey = adjusted_photo_survey
    previous, = measure_survey(survey).faces
    path = transforms_path(survey)
    saved = read_record(path, TRANSFORMS)
    saved["body"].pop(FITTED_PHOTO_INPUT_VERSION)
    write_record(path, TRANSFORMS, saved["body"], root=survey, created=saved["created"], inputs=saved["inputs"])

    with pytest.raises(InvalidMeasurement, match="Run cloudet migrate"):
        measure_survey(survey)
    migrate_project(survey)

    current, = measure_survey(survey).faces
    np.testing.assert_array_equal(current.value, previous.value)
