"""Recipe construction operand names and input validation."""

import pytest

from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.ops import CONSTRUCTION_OPS, RECIPE_OPERAND_KEYS, RECIPE_SCALAR_KEYS
from cloudet.data.survey.recipe_checks import parse_construct_step


def test_construction_fields_use_recipe_keys():
    assert {field.step_key for op in CONSTRUCTION_OPS for field in op.operands} <= RECIPE_OPERAND_KEYS.keys()
    assert {field.step_key for op in CONSTRUCTION_OPS for field in op.scalars} <= RECIPE_SCALAR_KEYS.keys()


def test_offset_converts_distance_to_number():
    step = {"op": "offset", "id": "raised", "plane": "base", "distance_mm": "12.5"}
    result = parse_construct_step(step, where="construct")

    assert result.values["distance_mm"] == 12.5


def test_offset_rejects_invalid_distance():
    step = {"op": "offset", "id": "raised", "plane": "base", "distance_mm": "near"}

    with pytest.raises(InvalidMeasurement, match="expected number"):
        parse_construct_step(step, where="construct")


def test_intersection_rejects_equal_planes():
    step = {"op": "intersect_planes", "id": "axis", "plane_a": "base", "plane_b": "base"}

    with pytest.raises(InvalidMeasurement, match="operands must differ"):
        parse_construct_step(step, where="construct")


def test_normal_intersection_converts_start():
    """Normal intersection converts start point."""
    step = {
        "op": "intersect_normal_plane", "id": "hit",
        "source_plane": "front", "destination_plane": "back", "through": ["1", 2, 3],
    }
    result = parse_construct_step(step, where="construct")

    assert tuple(result.values["through"]) == (1.0, 2.0, 3.0)
