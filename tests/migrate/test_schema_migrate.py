"""Schema migration: recipe v1→v2, plane abcd→normal/d, migrate CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.cli.storage import build_migrate_parser
from cloudet.core.plane import Plane
from tests.support.project_records import read_project_json
from cloudet.data.schema import (
    RECIPE_VERSION,
    migrate_recipe,
    plane_from_json,
    plane_to_json,
)
from cloudet.migrate.geometry_records import migrate_geometry
from cloudet.migrate.previous_mark_records import migrate_group_doc
from cloudet.migrate.project_formats import migrate_project


def test_plane_json_roundtrip():
    plane = Plane(np.array([0.0, 0.0, 1.0]), -12.5)
    rec = plane_to_json(plane)
    assert "normal" in rec and "d" in rec
    assert "abcd" not in rec
    back = plane_from_json(rec)
    np.testing.assert_allclose(back.as_array(), plane.as_array())


def test_plane_from_legacy_abcd():
    plane = plane_from_json({"abcd": [0.0, 1.0, 0.0, -3.0]})
    np.testing.assert_allclose(plane.as_array(), [0.0, 1.0, 0.0, -3.0])


@pytest.fixture
def migrated_recipe():
    return migrate_recipe({
        "version": 1,
        "units": "mm",
        "faces": {"wall": {"from": "group", "name": "G0"}},
        "construct": [
            {"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0},
            {"id": "axis", "op": "intersect_planes", "a": "in", "b": "wall"},
            {"id": "hit", "op": "intersect_normal_plane", "src": "wall", "dst": "in"},
        ],
        "measures": [
            {"id": "d", "op": "distance_points", "a": "p0", "b": "p1"},
            {"id": "ap", "op": "angle_planes", "a": "wall", "b": "in"},
        ],
    })


def test_recipe_renames_geometry_operands(migrated_recipe):
    """Recipe migration renames construction operands."""
    offset, intersection, normal = migrated_recipe["construct"]
    assert migrated_recipe["version"] == RECIPE_VERSION
    assert offset["plane"] == "wall"
    assert "of" not in offset
    assert intersection["plane_a"] == "in"
    assert intersection["plane_b"] == "wall"
    assert "a" not in intersection
    assert normal["source_plane"] == "wall"
    assert normal["destination_plane"] == "in"


def test_recipe_renames_measurement_operands(migrated_recipe):
    """Recipe migration renames measurement operands."""
    distance, angle = migrated_recipe["measures"]
    assert distance["point_a"] == "p0"
    assert angle["plane_a"] == "wall"


@pytest.fixture
def migrated_geometry():
    return migrate_geometry({
        "planes": {
            "wall": {"kind": "plane", "abcd": [0.0, 0.0, 1.0, 0.0], "of": ["src"], "provenance": "offset"}
        },
        "lines": {},
        "points": {},
        "recipe": {"echo": {
            "version": 1, "construct": [{"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0}]
        }},
    })


def test_geometry_updates_plane_record(migrated_geometry):
    """Geometry migration updates plane record."""
    wall = migrated_geometry["planes"]["wall"]
    assert wall["normal"] == [0.0, 0.0, 1.0]
    assert wall["d"] == 0.0
    assert "abcd" not in wall
    assert wall["parents"] == ["src"]
    assert "of" not in wall


def test_geometry_updates_recipe_echo(migrated_geometry):
    """Geometry migration updates recipe echo."""
    assert migrated_geometry["recipe"]["echo"]["construct"][0]["plane"] == "wall"


def test_migrate_group_doc():
    doc = {
        "fit": {
            "planes": [
                {
                    "plane_index": 0,
                    "abcd": [1.0, 0.0, 0.0, -2.0],
                    "status": "ok",
                }
            ]
        }
    }
    out = migrate_group_doc(doc)
    p = out["fit"]["planes"][0]
    assert p["normal"] == [1.0, 0.0, 0.0]
    assert p["d"] == -2.0
    assert "abcd" not in p


@pytest.fixture
def older_project(tmp_path):
    groups = tmp_path / "groups"
    groups.mkdir()
    group = groups / "group_000.json"
    group.write_text(json.dumps({
        "fit": {"planes": [{"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -1.0], "status": "ok"}]}
    }))
    (tmp_path / "recipe.json").write_text(json.dumps({
        "version": 1, "faces": {},
        "construct": [{"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0}],
    }))
    (tmp_path / "geometry.json").write_text(json.dumps({
        "planes": {"wall": {"abcd": [1.0, 0.0, 0.0, 0.0], "of": ["x"]}},
        "lines": {}, "points": {},
    }))
    return tmp_path, group


def test_project_dry_run_lists_changes(older_project):
    """Project dry run lists changes without writing."""
    root, group = older_project
    assert len(migrate_project(root, dry_run=True)) == 3
    assert read_project_json(group)["fit"]["planes"][0]["abcd"]


def test_cli_dry_run_does_not_write(older_project):
    """Cli dry run leaves project unchanged."""
    root, group = older_project
    assert main(["migrate", str(root), "--dry-run"]) == 0
    assert "abcd" in read_project_json(group)["fit"]["planes"][0]


@pytest.mark.parametrize("option", ["--recipe", "--geometry"])
def test_missing_explicit_input_refuses_run(older_project, capsys, option):
    root, group = older_project
    original = group.read_bytes()
    missing = root / "missing.json"

    assert main(["migrate", str(root), option, str(missing)]) == 1
    assert "Migration input is missing" in capsys.readouterr().err
    assert group.read_bytes() == original


@pytest.fixture
def cli_migrated_project(older_project):
    root, _ = older_project
    assert main(["migrate", str(root)]) == 0
    return older_project


def test_cli_migrates_project_records(cli_migrated_project):
    root, group = cli_migrated_project
    plane = read_project_json(group)["fit"]["planes"][0]
    assert plane["normal"] == [0.0, 0.0, 1.0]
    assert "abcd" not in plane
    recipe = read_project_json(root / "recipe.json")
    assert recipe["version"] == RECIPE_VERSION
    assert recipe["construct"][0]["plane"] == "wall"
    wall = read_project_json(root / "geometry.json")["planes"]["wall"]
    assert wall["parents"] == ["x"]
    assert "abcd" not in wall


def test_migrated_project_needs_no_changes(cli_migrated_project):
    root, _ = cli_migrated_project
    assert migrate_project(root) == []


def test_migrate_parser():
    p = build_migrate_parser()
    args = p.parse_args(["proj", "--recipe", "r.json", "--geometry", "g.json", "--dry-run"])
    assert args.project_dir == "proj"
    assert args.recipe == "r.json"
    assert args.geometry == "g.json"
    assert args.dry_run is True
