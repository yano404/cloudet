"""Check that recipe conversion keeps the version used by saved measurements."""

from contextlib import contextmanager
import json

import pytest

from cloudet.data.calculation_values import VALUE_VERSION
from cloudet.data.exports import write_export
from cloudet.data.files import content_digest, project_writer
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.input_versions import measurement_version_changes
from cloudet.data.records import UnsupportedRecord, conversion_backup_path, previous_record_path, read_record
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_checks import check_recipe
from cloudet.measure.recipe_files import load_recipe
from cloudet.migrate import project_formats
from cloudet.migrate.project_formats import migrate_project


@pytest.fixture
def former_recipe():
    return {"version": 1, "faces": {"base": {"face_id": "a"}},
            "construct": [{"id": "raised", "op": "offset", "of": "base", "distance_mm": 3.}]}


def test_requires_current_operands(former_recipe):
    with pytest.raises(InvalidMeasurement, match="cloudet migrate"):
        check_recipe(former_recipe)


def test_saved_measurement_keeps_input(project_root, former_recipe, measurement_record):
    path = project_root / "design.json"
    path.write_text(json.dumps(former_recipe), encoding="utf-8")
    measured = measurement_record([{"path": path.name, "digest": content_digest(path.read_bytes())}])
    source = measured.read_bytes()
    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        measurement_version_changes(project_root, read_record(measured, MEASURE_RESULTS)["inputs"])
    assert measured.read_bytes() == source
    migrate_project(project_root, recipe_path=path)
    provenance = read_record(measured, MEASURE_RESULTS)["inputs"]

    assert check_recipe(load_recipe(path)).constructions[0].values["plane"] == "base"
    assert not measurement_version_changes(project_root, provenance)

    updated = load_recipe(path)
    updated["construct"][0]["distance_mm"] = 5.0
    store_payload(path, RECIPE, updated)

    assert measurement_version_changes(project_root, provenance) == {path.name: "changed"}


def test_replaced_input_stays_unverified(project_root, measurement_record):
    path = project_root / "points.bin"
    path.write_bytes(b"different bytes")
    digest = content_digest(b"original bytes")
    measured = measurement_record([{"path": path.name, "digest": digest}])

    migrate_project(project_root)

    provenance = read_record(measured, MEASURE_RESULTS)["inputs"]
    assert measurement_version_changes(project_root, provenance) == {path.name: "changed"}
    assert not migrate_project(project_root)

    path.write_bytes(b"original bytes")
    migrate_project(project_root)

    verified = read_record(measured, MEASURE_RESULTS)["inputs"]
    assert not measurement_version_changes(project_root, verified)


def test_keeps_both_restoration_copies(project_root, former_recipe):
    path = project_root / "recipe.json"
    store_payload(path, RECIPE, former_recipe)
    earlier = path.read_bytes()
    former_recipe["construct"][0]["distance_mm"] = 5.0
    store_payload(path, RECIPE, former_recipe, backup_previous=True)
    original = path.read_bytes()
    before_conversion = conversion_backup_path(path, original)
    ordinary_backup = previous_record_path(path)

    migrate_project(project_root, dry_run=True)
    assert ordinary_backup.read_bytes() == earlier
    assert not before_conversion.exists()
    migrate_project(project_root)

    assert before_conversion.read_bytes() == original
    assert ordinary_backup.read_bytes() == earlier
    assert migrate_project(project_root) == []


@pytest.mark.parametrize("value_version", (False, True))
def test_upgrades_portable_face_operands(project_root, former_recipe, measurement_record, value_version):
    path = project_root.parent / "design.json"
    former_recipe["version"] = 2
    former_recipe["faces"]["base"] = {"object": "Frame", "face": "Upper"}
    write_export(path, FACE_RECIPE_EXPORT, former_recipe, project=project_root)
    original = path.read_bytes()
    digest = content_digest(original)
    provenance = {"path": "../design.json", "digest": digest}
    if value_version:
        provenance["values"] = VALUE_VERSION + digest
    measured = measurement_record([provenance])

    assert set(migrate_project(project_root, recipe_path=path, dry_run=True)) == {str(path), str(measured)}
    assert path.read_bytes() == original
    migrate_project(project_root, recipe_path=path)

    document = json.loads(path.read_bytes())
    before = json.loads(original)
    assert document["format"] == before["format"]
    assert document["created"] == before["created"]
    assert conversion_backup_path(path, original).read_bytes() == original
    assert load_recipe(path)["construct"][0]["plane"] == "base"
    assert not measurement_version_changes(project_root, read_record(measured, MEASURE_RESULTS)["inputs"])
    assert migrate_project(project_root, recipe_path=path) == []


def test_reads_after_taking_external_lock(project_root, former_recipe, monkeypatch):
    other = project_root.parent / "external"
    other.mkdir()
    path = other / "design.json"
    write_export(path, FACE_RECIPE_EXPORT, former_recipe, project=project_root)
    writers = []

    @contextmanager
    def writer(folder):
        writers.append(folder)
        if folder == other:
            former_recipe["construct"][0]["distance_mm"] = 40.0
            write_export(path, FACE_RECIPE_EXPORT, former_recipe, project=project_root)
        with project_writer(folder):
            yield

    monkeypatch.setattr(project_formats, "project_writer", writer)

    migrate_project(project_root, recipe_path=path)

    assert load_recipe(path)["construct"][0]["distance_mm"] == 40.0
    assert writers == sorted((other, project_root))


@pytest.mark.parametrize("from_left", [True, False], ids=["left-to-right", "right-to-left"])
def test_cross_folder_lock_order(project_root, former_recipe, monkeypatch, from_left):
    other = project_root.parent / "sibling"
    other.mkdir()
    start, end = (project_root, other) if from_left else (other, project_root)
    path = end / "design.json"
    write_export(path, FACE_RECIPE_EXPORT, former_recipe, project=start)
    order = []

    @contextmanager
    def writer(folder):
        order.append(folder)
        with project_writer(folder):
            yield

    monkeypatch.setattr(project_formats, "project_writer", writer)
    migrate_project(start, recipe_path=path)

    assert order == sorted((project_root, other))
