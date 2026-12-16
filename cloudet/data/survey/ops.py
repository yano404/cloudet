"""Geometry operation definitions shared by recipe validation and forms."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Recipe JSON glossary (version 2) — keys appear in construct[] steps.
# ---------------------------------------------------------------------------
RECIPE_OPERAND_KEYS: dict[str, str] = {
    "plane": "Plane operand (offset source, intersections, normals, …).",
    "plane_a": "First plane operand.",
    "plane_b": "Second plane operand.",
    "plane_c": "Third plane for intersect_three_planes.",
    "line": "Axis / line operand.",
    "line_a": "First line operand (plane_from_two_lines, angle_lines).",
    "line_b": "Second line operand.",
    "point": "Point operand.",
    "point_a": "First point operand (line_from_two_points, distance_points).",
    "point_b": "Second point operand.",
    "axis": "Rotation axis (line) for rotate_line_about_line.",
    "source_plane": "Plane whose normal is cast (intersect_normal_plane).",
    "destination_plane": "Plane hit by the normal ray (intersect_normal_plane).",
}
RECIPE_SCALAR_KEYS: dict[str, str] = {
    "distance_mm": "Signed offset distance along the Hesse unit normal (mm).",
    "angle_deg": "Rotation angle about the axis; right-hand rule (degrees).",
}


@dataclass(frozen=True)
class OperandField:
    step_key: str
    kind: str  # plane | line | point
    label: str


@dataclass(frozen=True)
class ScalarField:
    step_key: str
    label: str
    suffix: str = ""
    minimum: float = -1.0e6
    maximum: float = 1.0e6
    decimals: int = 3
    step: float = 0.1
    default: float = 0.0


@dataclass(frozen=True)
class ConstructionOpDef:
    recipe_op: str
    menu_label: str
    apply_label: str
    result_kind: str  # plane | line | point
    operands: tuple[OperandField, ...] = ()
    scalars: tuple[ScalarField, ...] = ()
    operands_must_differ: bool = False
    hint: str = ""


@dataclass(frozen=True)
class MeasureOperandDef:
    key: str
    kind: str  # plane | line | point
    label: str


@dataclass(frozen=True)
class MeasureOpDef:
    op: str
    menu_label: str
    operands: tuple[MeasureOperandDef, MeasureOperandDef]


CONSTRUCTION_OPS: tuple[ConstructionOpDef, ...] = (
    ConstructionOpDef(
        "offset",
        "Offset plane",
        "Apply offset",
        "plane",
        operands=(OperandField("plane", "plane", "Plane"),),
        scalars=(
            ScalarField(
                "distance_mm",

                "Distance",
                suffix=" mm",
                step=0.1,
                default=12.0,
            ),
        ),
        hint="A plane parallel to a face, at a distance.",
    ),
    ConstructionOpDef(
        "intersect_planes",
        "Intersect 2 planes → axis",
        "Create axis",
        "line",
        operands=(
            OperandField("plane_a", "plane", "Plane A"),
            OperandField("plane_b", "plane", "Plane B"),
        ),

        operands_must_differ=True,
    ),
    ConstructionOpDef(
        "intersect_line_plane",
        "Line ∩ plane → point",
        "Create point",
        "point",
        operands=(
            OperandField("line", "line", "Axis"),
            OperandField("plane", "plane", "Plane"),
        ),

    ),
    ConstructionOpDef(
        "intersect_three_planes",
        "3 planes → corner",
        "Create corner",
        "point",
        operands=(
            OperandField("plane_a", "plane", "Plane A"),
            OperandField("plane_b", "plane", "Plane B"),
            OperandField("plane_c", "plane", "Plane C"),
        ),

    ),
    ConstructionOpDef(
        "line_from_point_normal",
        "Point + normal → axis",
        "Create axis",
        "line",
        operands=(
            OperandField("point", "point", "Point"),
            OperandField("plane", "plane", "Normal from"),
        ),

        hint=(
            "Axis through the point, direction = that plane's normal. "
            "The point does not have to lie on the plane."
        ),
    ),
    ConstructionOpDef(
        "line_from_two_points",
        "2 points → axis",
        "Create axis",
        "line",
        operands=(
            OperandField("point_a", "point", "Point A"),
            OperandField("point_b", "point", "Point B"),
        ),

        operands_must_differ=True,
        hint=(
            "Axis through both points. Direction is B − A "
            "(sign is fixed by the largest component)."
        ),
    ),
    ConstructionOpDef(
        "midpoint_line_planes",
        "Line ∩ 2 planes → midpoint",
        "Create midpoint",
        "point",
        operands=(
            OperandField("line", "line", "Axis"),
            OperandField("plane_a", "plane", "Plane A"),
            OperandField("plane_b", "plane", "Plane B"),
        ),

        operands_must_differ=True,
        hint=(
            "Hits of the axis on the two planes form a segment. "
            "The result is that segment's midpoint."
        ),
    ),
    ConstructionOpDef(
        "plane_from_plane_point",
        "Plane + point → parallel plane",
        "Create plane",
        "plane",
        operands=(
            OperandField("plane", "plane", "Plane"),
            OperandField("point", "point", "Point"),
        ),

        hint="Plane parallel to the source, passing through the point.",
    ),
    ConstructionOpDef(
        "plane_from_line_point",
        "Line + point → plane",
        "Create plane",
        "plane",
        operands=(
            OperandField("line", "line", "Axis"),
            OperandField("point", "point", "Point"),
        ),

        hint="Plane through the point with normal = the axis direction.",
    ),
    ConstructionOpDef(
        "plane_from_two_lines",
        "2 lines → plane",
        "Create plane",
        "plane",
        operands=(
            OperandField("line_a", "line", "Axis A"),
            OperandField("line_b", "line", "Axis B"),
        ),

        operands_must_differ=True,
        hint=(
            "Plane containing both axes. They must be coplanar (intersect or "
            "parallel in the same plane); skew lines are rejected."
        ),
    ),
    ConstructionOpDef(
        "rotate_plane_about_line",
        "Rotate plane about axis",
        "Rotate plane",
        "plane",
        operands=(
            OperandField("plane", "plane", "Plane"),
            OperandField("line", "line", "Axis"),
        ),
        scalars=(
            ScalarField(
                "angle_deg",

                "Angle",
                suffix=" °",
                minimum=-360.0,
                maximum=360.0,
                step=1.0,
                default=0.0,
            ),
        ),

        hint=(
            "Rotate the plane rigidly about the axis. The axis does not have "
            "to lie in the plane. When FRAME axis and origin are set, aligned "
            "X/Y/Z and origin/planes appear in the matching lists. Positive "
            "angle follows the right-hand rule. Rotation about a "
            "normal-direction axis leaves an infinite plane unchanged."
        ),
    ),
    ConstructionOpDef(
        "rotate_point_about_line",
        "Rotate point about axis",
        "Rotate point",
        "point",
        operands=(
            OperandField("point", "point", "Point"),
            OperandField("line", "line", "Axis"),
        ),
        scalars=(
            ScalarField(
                "angle_deg",

                "Angle",
                suffix=" °",
                minimum=-360.0,
                maximum=360.0,
                step=1.0,
                default=0.0,
            ),
        ),

        hint="Rotate the point about the axis. Positive angle follows the right-hand rule.",
    ),
    ConstructionOpDef(
        "rotate_line_about_line",
        "Rotate line about axis",
        "Rotate line",
        "line",
        operands=(
            OperandField("line", "line", "Line"),
            OperandField("axis", "line", "Axis"),
        ),
        scalars=(
            ScalarField(
                "angle_deg",

                "Angle",
                suffix=" °",
                minimum=-360.0,
                maximum=360.0,
                step=1.0,
                default=0.0,
            ),
        ),

        operands_must_differ=True,
        hint="Rotate the line rigidly about another axis. Positive angle follows the right-hand rule.",
    ),
    ConstructionOpDef(
        "intersect_normal_plane",
        "Normal ∩ plane → point",
        "Create point",
        "point",
        operands=(
            OperandField("source_plane", "plane", "Normal from"),
            OperandField("destination_plane", "plane", "Hit plane"),
        ),

        operands_must_differ=True,
        hint=(
            "Ray along the source plane's normal from the source overlay "
            "(the patch you see) intersecting the destination plane. "
            "Nearly perpendicular planes send the hit far away."
        ),
    ),
)

MEASURE_OPS: tuple[MeasureOpDef, ...] = (
    MeasureOpDef(
        "distance_points",
        "Distance (point - point)",
        (
            MeasureOperandDef("point_a", "point", "Point A"),
            MeasureOperandDef("point_b", "point", "Point B"),
        ),
    ),
    MeasureOpDef(
        "distance_point_plane",
        "Distance (point - plane)",
        (
            MeasureOperandDef("point", "point", "Point"),
            MeasureOperandDef("plane", "plane", "Plane"),
        ),
    ),
    MeasureOpDef(
        "distance_point_line",
        "Distance (point - line)",
        (
            MeasureOperandDef("point", "point", "Point"),
            MeasureOperandDef("line", "line", "Line"),
        ),
    ),
    MeasureOpDef(
        "angle_planes",
        "Angle (plane - plane)",
        (
            MeasureOperandDef("plane_a", "plane", "Plane A"),
            MeasureOperandDef("plane_b", "plane", "Plane B"),
        ),
    ),
    MeasureOpDef(
        "angle_lines",
        "Angle (line - line)",
        (
            MeasureOperandDef("line_a", "line", "Line A"),
            MeasureOperandDef("line_b", "line", "Line B"),
        ),
    ),
    MeasureOpDef(
        "angle_line_plane",
        "Angle (line - plane)",
        (
            MeasureOperandDef("line", "line", "Line"),
            MeasureOperandDef("plane", "plane", "Plane"),
        ),
    ),
)

CONSTRUCTION_BY_OP = {definition.recipe_op: definition for definition in CONSTRUCTION_OPS}
MEASURE_OPERAND_FIELDS = {
    definition.op: tuple((operand.key, operand.kind) for operand in definition.operands)
    for definition in MEASURE_OPS
}
