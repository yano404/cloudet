"""The saved Measure result payload consumed by display and comparison."""

from numbers import Real

from cloudet.data.record_validation import validate_record_payload
from cloudet.data.records import RecordFormat

MEASURE_RESULTS = RecordFormat("cloudet.measure_results", 1)


def _mapping(value, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location}: expected an object")
    return value


def _sequence(value, location):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{location}: expected a list")
    return value


def _text(value, location):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location}: expected a nonempty string")


def _numeric(value, location):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{location}: expected a number")


def _vector(value, length, location):
    values = _sequence(value, location)
    if len(values) != length:
        raise ValueError(f"{location}: expected {length} components")
    for component in values:
        _numeric(component, location)


def _faces(body):
    for face_id, value in _mapping(body.get("faces"), "faces").items():
        location = f"faces.{face_id}"
        face = _mapping(value, location)
        _text(face.get("name"), f"{location}.name")
        _sequence(face.get("warnings"), f"{location}.warnings")
        if "plane" in face:
            _vector(face["plane"], 4, f"{location}.plane")
            _vector(face.get("anchor_xyz_mm"), 3, f"{location}.anchor_xyz_mm")
        if "sources" in face:
            for index, source in enumerate(_sequence(face["sources"], f"{location}.sources")):
                _mapping(source, f"{location}.sources[{index}]")


def _assembly(body):
    assembly = _mapping(body.get("assembly"), "assembly")
    for field in ("planes", "lines", "points", "recipe"):
        _mapping(assembly.get(field), f"assembly.{field}")
    for field in ("aligned", "frame"):
        if assembly.get(field) is not None:
            _mapping(assembly[field], f"assembly.{field}")
    _sequence(assembly.get("warnings"), "assembly.warnings")
    recipe = assembly["recipe"]
    for index, step in enumerate(_sequence(recipe.get("construct", ()), "assembly.recipe.construct")):
        _mapping(step, f"assembly.recipe.construct[{index}]")
    ids = set()
    for index, row in enumerate(_sequence(assembly.get("measurements"), "assembly.measurements")):
        location = f"assembly.measurements[{index}]"
        entry = _mapping(row, location)
        identity = entry.get("id")
        _text(identity, f"{location}.id")
        if identity in ids:
            raise ValueError(f"{location}.id: repeated measurement {identity!r}")
        ids.add(identity)
        _text(entry.get("unit"), f"{location}.unit")
        _numeric(entry.get("value"), f"{location}.value")


def validate_survey_record(body, identity):
    """Check the result identity and the structure of a complete saved measurement."""
    _text(body.get("solution_id"), "solution_id")
    if body["solution_id"] != identity:
        raise ValueError(f"solution_id: expected {identity!r}")
    _text(body.get("frame"), "frame")
    _sequence(body.get("warnings"), "warnings")
    _sequence(body.get("point_samples"), "point_samples")
    for face_id, rows in _mapping(body.get("comparisons"), "comparisons").items():
        for index, row in enumerate(_sequence(rows, f"comparisons.{face_id}")):
            _mapping(row, f"comparisons.{face_id}[{index}]")
    _faces(body)
    _assembly(body)
    validate_record_payload(MEASURE_RESULTS.name, body)
    return body
