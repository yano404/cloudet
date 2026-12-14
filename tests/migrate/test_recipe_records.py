"""Check that recipe conversion keeps the version used by saved measurements."""

import json

import pytest

from cloudet.data.exports import write_export
from cloudet.data.files import content_digest
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.input_versions import measurement_version_changes
from cloudet.data.records import conversion_backup_path, previous_record_path
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_checks import check_recipe
from cloudet.measure.recipe_files import load_recipe
from cloudet.migrate.project_formats import migrate_project


@pytest.fixture
def former_recipe():
    return {"version": 1, "faces": {"base": {"face_id": "a"}},
            "construct": [{"id": "raised", "op": "offset", "of": "base", "distance_mm": 3.}]}


def test_requires_current_operands(former_recipe):
    with pytest.raises(InvalidMeasurement, match="cloudet migrate"):
        check_recipe(former_recipe)


def test_saved_measurement_keeps_input(project_root, former_recipe):
    path = project_root / "design.json"
    path.write_text(json.dumps(former_recipe), encoding="utf-8")
    provenance = [{"path": path.name, "digest": content_digest(path.read_bytes())}]
    migrate_project(project_root, recipe_path=path)

    assert check_recipe(load_recipe(path)).constructions[0].values["plane"] == "base"
    assert not measurement_version_changes(project_root, provenance)

    updated = load_recipe(path)
    updated["construct"][0]["distance_mm"] = 5.0
    store_payload(path, RECIPE, updated)

    assert measurement_version_changes(project_root, provenance) == {path.name: "changed"}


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


def test_upgrades_portable_face_operands(project_root, former_recipe):
    path = project_root.parent / "design.json"
    former_recipe["version"] = 2
    former_recipe["faces"]["base"] = {"object": "Frame", "face": "Upper"}
    write_export(path, FACE_RECIPE_EXPORT, former_recipe, project=project_root)
    original = path.read_bytes()
    provenance = [{"path": "../design.json", "digest": content_digest(original)}]

    assert migrate_project(project_root, recipe_path=path, dry_run=True) == [str(path)]
    assert path.read_bytes() == original
    migrate_project(project_root, recipe_path=path)

    document = json.loads(path.read_bytes())
    before = json.loads(original)
    assert document["format"] == before["format"]
    assert document["created"] == before["created"]
    assert conversion_backup_path(path, original).read_bytes() == original
    assert load_recipe(path)["construct"][0]["plane"] == "base"
    assert not measurement_version_changes(project_root, provenance)
    assert migrate_project(project_root, recipe_path=path) == []
