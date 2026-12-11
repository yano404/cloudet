"""Schema migration: recipe v1→v2, plane abcd→normal/d, migrate CLI."""

from __future__ import annotations

import json

import numpy as np

from cloudet.cli import main
from cloudet.cli_storage import build_migrate_parser
from cloudet.core.plane import Plane
from support import read_project_json
from cloudet.data.schema import (
    RECIPE_VERSION,
    migrate_geometry,
    migrate_group_doc,
    migrate_project,
    migrate_recipe,
    plane_from_json,
    plane_to_json,
)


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


def test_migrate_recipe_renames_construct_and_measures():
    doc = {
        "version": 1,
        "units": "mm",
        "faces": {"wall": {"from": "group", "name": "G0"}},
        "construct": [
            {"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0},
            {"id": "axis", "op": "intersect_planes", "a": "in", "b": "wall"},
            {
                "id": "hit",
                "op": "intersect_normal_plane",
                "src": "wall",
                "dst": "in",
            },
        ],
        "measures": [
            {"id": "d", "op": "distance_points", "a": "p0", "b": "p1"},
            {"id": "ap", "op": "angle_planes", "a": "wall", "b": "in"},
        ],
    }
    out = migrate_recipe(doc)
    assert out["version"] == RECIPE_VERSION
    assert out["construct"][0]["plane"] == "wall"
    assert "of" not in out["construct"][0]
    assert out["construct"][1]["plane_a"] == "in"
    assert out["construct"][1]["plane_b"] == "wall"
    assert "a" not in out["construct"][1]
    assert out["construct"][2]["source_plane"] == "wall"
    assert out["construct"][2]["destination_plane"] == "in"
    assert out["measures"][0]["point_a"] == "p0"
    assert out["measures"][1]["plane_a"] == "wall"


def test_migrate_plane_record_and_geometry():
    geo = {
        "planes": {
            "wall": {
                "kind": "plane",
                "abcd": [0.0, 0.0, 1.0, 0.0],
                "of": ["src"],
                "provenance": "offset",
            }
        },
        "lines": {},
        "points": {},
        "recipe": {
            "echo": {
                "version": 1,
                "construct": [
                    {"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0}
                ],
            }
        },
    }
    out = migrate_geometry(geo)
    wall = out["planes"]["wall"]
    assert wall["normal"] == [0.0, 0.0, 1.0]
    assert wall["d"] == 0.0
    assert "abcd" not in wall
    assert wall["parents"] == ["src"]
    assert "of" not in wall
    assert out["recipe"]["echo"]["construct"][0]["plane"] == "wall"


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


def test_migrate_project_and_cli(tmp_path):
    groups = tmp_path / "groups"
    groups.mkdir()
    group_doc = {
        "fit": {
            "planes": [
                {"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -1.0], "status": "ok"}
            ]
        }
    }
    group_path = groups / "group_000.json"
    group_path.write_text(json.dumps(group_doc))

    recipe = {
        "version": 1,
        "faces": {},
        "construct": [
            {"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0}
        ],
    }
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))

    geometry = {
        "planes": {
            "wall": {"kind": "plane", "abcd": [1.0, 0.0, 0.0, 0.0], "of": ["x"]}
        },
        "lines": {},
        "points": {},
    }
    geometry_path = tmp_path / "geometry.json"
    geometry_path.write_text(json.dumps(geometry))

    dry = migrate_project(tmp_path, dry_run=True)
    assert len(dry) == 3
    assert read_project_json(group_path)["fit"]["planes"][0]["abcd"]

    assert main(["migrate", str(tmp_path), "--dry-run"]) == 0
    assert "abcd" in read_project_json(group_path)["fit"]["planes"][0]

    assert main(["migrate", str(tmp_path)]) == 0
    g = read_project_json(group_path)
    assert g["fit"]["planes"][0]["normal"] == [0.0, 0.0, 1.0]
    assert "abcd" not in g["fit"]["planes"][0]
    r = read_project_json(recipe_path)
    assert r["version"] == RECIPE_VERSION
    assert r["construct"][0]["plane"] == "wall"
    geo = read_project_json(geometry_path)
    assert geo["planes"]["wall"]["parents"] == ["x"]
    assert "abcd" not in geo["planes"]["wall"]

    # Second pass is a no-op.
    assert migrate_project(tmp_path) == []


def test_migrate_parser():
    p = build_migrate_parser()
    args = p.parse_args(["proj", "--recipe", "r.json", "--geometry", "g.json", "--dry-run"])
    assert args.project_dir == "proj"
    assert args.recipe == "r.json"
    assert args.geometry == "g.json"
    assert args.dry_run is True
