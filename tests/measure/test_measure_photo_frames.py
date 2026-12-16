"""Compare saved positions only when the measured photo values support their frame."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.data.calculation_values import VALUE_VERSION, calculation_input_version
from cloudet.data.files import capture_reads, content_digest
from cloudet.data.formats import RECIPE, TRANSFORMS, load_payload, store_payload
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_path, save_photogrammetry
from cloudet.data.records import previous_record_path, read_record, record_inputs, write_record
from cloudet.data.registration_files import transforms_path
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.measure_records import compare_measure_results, read_recorded_survey
from cloudet.measure.survey_workflow import refit_switched_survey, run_survey
from cloudet.register.results import adjust_project
from tests.support.reference_testbed import HELD, saved_reference_project
from tests.support.survey_testbed import fixed_adjustment, opposing_faces_project


def _photo_version(root):
    path = photogrammetry_path(root)
    raw = path.read_bytes()
    return calculation_input_version(root, path.relative_to(root).as_posix(), raw), record_inputs(root, {path: raw})


def _adjustment(root, identity, version, photo_receipt):
    fixed_adjustment(root, identity)
    path = transforms_path(root)
    document = load_payload(path, TRANSFORMS)
    document["reference"] = {"kind": "photogrammetry"}
    document["photogrammetry"] = {
        "similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., 0.], "scale": 1.},
    }
    if version is not None:
        document["observation_versions"] = {photo_receipt[0]["path"]: version}
    store_payload(path, TRANSFORMS, document, root=root, inputs=photo_receipt)


@pytest.fixture
def photo_faces(tmp_path):
    opposing_faces_project(tmp_path)
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("P1", (0., 1., 2.))]))
    return tmp_path


@pytest.mark.parametrize("version_kind", ["recorded", "missing", "raw", "prefixed raw", "different", "wrong type"])
def test_measure_uses_only_a_version_supported_by_its_photo_input(photo_faces, version_kind):
    version, receipt = _photo_version(photo_faces)
    recorded = {"recorded": version, "missing": None, "raw": receipt[0]["digest"],
                "prefixed raw": VALUE_VERSION + receipt[0]["digest"], "different": VALUE_VERSION + "a" * 64,
                "wrong type": None}
    _adjustment(photo_faces, "applied", recorded[version_kind], receipt)
    if version_kind == "wrong type":
        path = transforms_path(photo_faces)
        observed = load_payload(path, TRANSFORMS)
        store_payload(path, TRANSFORMS, {**observed, "observation_versions": [version]},
                      root=photo_faces, inputs=receipt)
    expected = version if version_kind == "recorded" else None

    state = refit_switched_survey(photo_faces, "applied")
    assert state.record.body.get("photo_frame_version") == expected
    assert read_recorded_survey(photo_faces, "applied").body.get("photo_frame_version") == expected


def test_actual_adjustment_frame_survives_two_photo_note_edits(tmp_path):
    root = saved_reference_project(tmp_path)
    adjust_project(root, replace(HELD, reference="photogrammetry"))
    save_objects(root, Objects())
    version, receipt = _photo_version(root)
    adjustment = read_record(transforms_path(root), TRANSFORMS)
    assert receipt[0] in adjustment["inputs"]
    assert adjustment["body"]["observation_versions"][receipt[0]["path"]] == version
    assert run_survey(root).measurement.photo_frame_version == version
    photo = photogrammetry_path(root)
    for note in ("first note", "second note"):
        saved = load_photogrammetry(root)
        points = [replace(saved.points[0], note=note), *saved.points[1:]]
        save_photogrammetry(root, replace(saved, points=points))
    assert content_digest(photo.read_bytes()) != receipt[0]["digest"]
    assert content_digest(previous_record_path(photo).read_bytes()) != receipt[0]["digest"]
    assert run_survey(root).measurement.photo_frame_version == version


def _recipe(root, through):
    path = root / "compare-recipe.json"
    step = {"id": "hit", "op": "intersect_normal_plane", "source_plane": "left", "destination_plane": "right"}
    if through:
        step["through"] = [0., 0., 0.]
    return store_payload(path, RECIPE, {
        "faces": {name: {"face_id": name} for name in ("left", "right")},
        "construct": [step],
        "measures": [{"id": "gap", "op": "distance_point_plane", "point": "hit", "plane": "left"}],
    }, root=root)


@pytest.mark.parametrize("through", [False, True])
def test_saved_photogrammetry_comparison_uses_only_its_recorded_evidence(photo_faces, through, capsys):
    recipe = _recipe(photo_faces, through)
    version, receipt = _photo_version(photo_faces)
    for identity in ("first", "second"):
        _adjustment(photo_faces, identity, version, receipt)
        run_survey(photo_faces, recipe_path=recipe)

    _adjustment(photo_faces, "unknown", None, receipt)
    run_survey(photo_faces, recipe_path=recipe)
    photo = photogrammetry_path(photo_faces)
    save_photogrammetry(photo_faces, PhotoSet([PhotoPoint("P1", (0., 3., 2.))]))
    different, different_receipt = _photo_version(photo_faces)
    assert different != version
    _adjustment(photo_faces, "different", different, different_receipt)
    run_survey(photo_faces, recipe_path=recipe)
    photo.unlink()
    with capture_reads(include_missing=True) as reads:
        _, _, equal, notes = compare_measure_results(photo_faces, "first", "second")
        assert len(notes) == 1
        assert dict((name, value) for name, value, _ in equal) == {
            "face left": 0., "face right": 0., "measurement gap": 0.,
        }
        for second in ("unknown", "different"):
            _, _, rows, notes = compare_measure_results(photo_faces, "first", second)
            assert any("shared photogrammetry frame could not be verified" in note for note in notes)
            assert rows == (() if through else (("measurement gap", 0., "mm"),))
    assert photo.resolve() not in reads
    assert main(["measure", "diff", str(photo_faces), "first", "unknown"]) == 0
    output = capsys.readouterr().out
    assert "Absolute face positions are not compared." in output and "face left |" not in output
    assert ("measurement gap |" in output) is not through


@pytest.mark.parametrize("damage", ["missing", "absent", "conflicting", "prefixed raw", "arbitrary"])
def test_old_or_inconsistent_frame_claims_do_not_affect_relative_comparison(photo_faces, damage):
    recipe = _recipe(photo_faces, False)
    version, receipt = _photo_version(photo_faces)
    for identity in ("first", "second"):
        _adjustment(photo_faces, identity, version, receipt)
        path = run_survey(photo_faces, recipe_path=recipe).saved
        document = read_record(path, MEASURE_RESULTS)
        inputs = document["inputs"]
        entry, = (item for item in inputs if item["path"] == receipt[0]["path"])
        if damage == "missing":
            inputs.remove(entry)
        elif damage == "absent":
            entry["present"] = False
        elif damage == "conflicting":
            inputs.append({**entry, "digest": "b" * 64})
        else:
            candidate = VALUE_VERSION + entry["digest"] if damage == "prefixed raw" else "other token"
            entry["values"] = document["body"]["photo_frame_version"] = candidate
        write_record(path, MEASURE_RESULTS, document["body"], root=photo_faces, inputs=inputs)
    _, _, rows, notes = compare_measure_results(photo_faces, "first", "second")
    assert rows == (("measurement gap", 0., "mm"),)
    assert any("shared photogrammetry frame could not be verified" in note for note in notes)
    historical = read_recorded_survey(photo_faces, "first")
    assert historical.body["faces"].keys() == {"left", "right"}


@pytest.mark.parametrize("input_name", ["scans.json", "registration/photogrammetry.json"])
def test_historical_comparison_requires_value_versions_for_present_inputs(photo_faces, input_name):
    recipe = _recipe(photo_faces, False)
    version, receipt = _photo_version(photo_faces)
    for identity in ("first", "second"):
        _adjustment(photo_faces, identity, version, receipt)
        path = run_survey(photo_faces, recipe_path=recipe).saved
    document = read_record(path, MEASURE_RESULTS)
    saved_input, = (entry for entry in document["inputs"] if entry["path"] == input_name)
    saved_input.pop("values")
    write_record(path, MEASURE_RESULTS, document["body"], root=photo_faces, inputs=document["inputs"])
    with pytest.raises(InvalidMeasurement, match="input versions"):
        compare_measure_results(photo_faces, "first", "second")
    with pytest.raises(InvalidMeasurement, match="input versions"):
        read_recorded_survey(photo_faces, "second")
