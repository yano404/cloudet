"""Build the center-and-size shortcut out of ordinary construction operations."""

from collections import defaultdict

OPPOSITE_SIDES = (("x", "L", "R"), ("y", "T", "B"), ("z", "U", "D"))
SIDE_NAMES = {"LEFT": "L", "RIGHT": "R", "TOP": "T", "BOTTOM": "B", "UP": "U", "DOWN": "D"}


def _object_recipe(prefix, sides, object_name):
    aliases = {side: f"{prefix}-{side}" for _, first, second in OPPOSITE_SIDES for side in (first, second)}
    faces = {alias: {"face_id": sides[side][0]} for side, alias in aliases.items()}
    corner = prefix + "-corner"
    construction = [{"op": "intersect_three_planes", "id": corner, "plane_a": aliases["L"],
                     "plane_b": aliases["T"], "plane_c": aliases["U"]}]
    measurements = []
    center = corner
    for axis, first, second in OPPOSITE_SIDES:
        line = f"{prefix}-{axis}-axis"
        next_center = f"{prefix}-{axis}-center"
        ends = [f"{prefix}-{axis}-{side}" for side in (first, second)]
        construction.append({"op": "line_from_point_normal", "id": line, "plane": aliases[first], "point": center})
        for side, end in zip((first, second), ends):
            construction.append({"op": "intersect_line_plane", "id": end, "line": line, "plane": aliases[side]})
        construction.append({"op": "midpoint_line_planes", "id": next_center, "line": line,
                             "plane_a": aliases[first], "plane_b": aliases[second]})
        measurements.append({"op": "distance_points", "id": f"{prefix}-{axis}-size",
                             "point_a": ends[0], "point_b": ends[1], "label": f"{object_name} {axis} size"})
        center = next_center
    return faces, construction, measurements


def dimension_recipe(owners):
    """Only assemble objects whose opposite faces are all assigned unambiguously."""
    names, directions = {}, defaultdict(lambda: defaultdict(list))
    for face_id, owner in owners.items():
        if owner is None:
            continue
        object_id, name, direction = owner
        names[object_id] = name
        direction = (direction or "").strip().upper()
        directions[object_id][SIDE_NAMES.get(direction, direction)].append(face_id)
    recipe = {"units": "mm", "faces": {}, "construct": [], "measures": []}
    warnings = []
    for index, (object_id, name) in enumerate(names.items(), start=1):
        sides = directions[object_id]
        missing = [side for _, first, second in OPPOSITE_SIDES for side in (first, second) if len(sides[side]) != 1]
        if missing:
            warnings.append(f"{name}: cannot compute center and sizes. Missing or ambiguous faces: {', '.join(missing)}.")
            continue
        faces, construction, measurements = _object_recipe(f"object-{index}", sides, name)
        recipe.setdefault("automatic_dimensions", {})[object_id] = [step["id"] for step in (*construction, *measurements)]
        recipe["faces"].update(faces)
        recipe["construct"].extend(construction)
        recipe["measures"].extend(measurements)
    if not names:
        warnings.append("Cannot compute center and sizes. No faces are assigned to objects.")
    return recipe, warnings
