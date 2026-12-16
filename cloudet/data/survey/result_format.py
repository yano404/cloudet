"""The saved Measure result payload consumed by display and comparison."""

from math import fsum, isfinite
from numbers import Real

import numpy as np

from cloudet.core.covariance_numerics import require_positive_covariance
from cloudet.data.record_validation import validate_record_payload
from cloudet.data.records import RecordFormat, read_record
from cloudet.data.survey.paths import result_path

from cloudet.data.survey.investigations import Investigation
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.ops import MEASURE_OPERAND_FIELDS


ASSEMBLY_COMPONENTS = ("combined", "connection", "fit", "photogrammetry", "assumed_error")
_REQUIRED_ASSEMBLY_COMPONENTS = frozenset(ASSEMBLY_COMPONENTS[:-1])
_INVESTIGATION_CODES = frozenset(reason.value for reason in Investigation)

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


def _matrix(value, rows, columns, location):
    values = _sequence(value, location)
    if len(values) != rows:
        raise ValueError(f"{location}: expected {rows} rows")
    for row in values:
        _vector(row, columns, location)


def _covariance_matrix(matrix, size, location):
    _matrix(matrix, size, size, location)
    try:
        finite = all(isfinite(value) for row in matrix for value in row)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{location}: expected finite values")
    require_positive_covariance(np.asarray(matrix, dtype=np.float64), location)


def _covariance(value, location, *, fitted_face=False):
    components = {} if value is None else _mapping(value, location)
    for component, matrix in components.items():
        if matrix is not None:
            _covariance_matrix(matrix, 3, f"{location}.{component}")
    combined = components.get("combined")
    if combined is None:
        if fitted_face or components.get("fit") is not None:
            raise ValueError(f"{location}.combined: expected covariance for the fit")
        return
    missing = [name for name in ASSEMBLY_COMPONENTS[1:-1] if components.get(name) is None]
    if missing:
        raise ValueError(f"{location}: missing covariance for {', '.join(missing)}")
    parts = [components[name] for name in ASSEMBLY_COMPONENTS[1:] if components.get(name) is not None]
    _validate_covariance_sum(combined, parts, f"{location}.combined")


def _probability(value, location):
    if value is not None:
        _numeric(value, location)
        if not 0 <= value <= 1:
            raise ValueError(f"{location}: expected a probability between zero and one")


def _comparisons(body):
    faces = _mapping(body.get("faces"), "faces")
    comparisons = _mapping(body.get("comparisons"), "comparisons")
    missing = [face_id for face_id, face in faces.items() if face.get("sources") and face_id not in comparisons]
    if missing:
        raise ValueError("Missing comparisons for fitted faces: " + ", ".join(missing))
    for face_id, rows in comparisons.items():
        location = f"comparisons.{face_id}"
        rows = _sequence(rows, location)
        face = _mapping(faces.get(face_id), f"faces.{face_id}")
        sources = face.get("sources", ())
        if len(rows) != len(sources):
            raise ValueError(f"{location}: expected one comparison for each fitted source")
        for index, (row, source) in enumerate(zip(rows, sources)):
            _comparison(row, source["label"], f"{location}[{index}]")


def _comparison(row, label, location):
    _mapping(row, location)
    if row.get("label") != label:
        raise ValueError(f"{location}.label: expected {label!r}")
    for field in ("difference_mm", "sigma_mm"):
        if row.get(field) is not None:
            _numeric(row[field], f"{location}.{field}")
    for field in ("tilt_mrad", "tilt_sigma_mrad"):
        if row.get(field) is not None:
            _vector(row[field], 2, f"{location}.{field}")
    for field in ("position_p", "tilt_p"):
        _probability(row.get(field), f"{location}.{field}")
    reason = row.get("investigation")
    if "investigation" not in row or (reason is not None and
                                      (not isinstance(reason, str) or reason not in _INVESTIGATION_CODES)):
        raise ValueError(f"{location}.investigation: invalid comparison reason")
    if not isinstance(row.get("advice", ""), str):
        raise ValueError(f"{location}.advice: expected text")
    for point in _sequence(row.get("points", ()), f"{location}.points"):
        point = _mapping(point, f"{location}.points")
        _text(point.get("name"), f"{location}.points.name")
        for field in ("difference_mm", "sigma_mm"):
            _numeric(point.get(field), f"{location}.points.{field}")
        _probability(point.get("p"), f"{location}.points.p")


def _faces(body):
    for face_id, value in _mapping(body.get("faces"), "faces").items():
        location = f"faces.{face_id}"
        face = _mapping(value, location)
        _text(face.get("name"), f"{location}.name")
        _sequence(face.get("warnings"), f"{location}.warnings")
        if "plane" in face:
            _vector(face["plane"], 4, f"{location}.plane")
            _vector(face.get("anchor_xyz_mm"), 3, f"{location}.anchor_xyz_mm")
        if "chart" in face:
            chart = _mapping(face["chart"], f"{location}.chart")
            _vector(chart.get("origin_xyz_mm"), 3, f"{location}.chart.origin_xyz_mm")
            _vector(chart.get("normal_xyz"), 3, f"{location}.chart.normal_xyz")
            _matrix(chart.get("axes"), 3, 2, f"{location}.chart.axes")
        if face.get("assumed_error_mm") is not None:
            _numeric(face["assumed_error_mm"], f"{location}.assumed_error_mm")
        _covariance(face.get("covariance"), f"{location}.covariance", fitted_face="plane" in face)
        if "sources" in face:
            for index, source in enumerate(_sequence(face["sources"], f"{location}.sources")):
                source_location = f"{location}.sources[{index}]"
                _mapping(source, source_location)
                _text(source.get("label"), f"{source_location}.label")
                if source.get("scan") is not None:
                    _text(source["scan"], f"{source_location}.scan")
                _covariance(source.get("covariance"), f"{source_location}.covariance")
                if "outline_xyz_mm" in source:
                    _matrix(source["outline_xyz_mm"], 4, 3, f"{source_location}.outline_xyz_mm")
                if "fit_members" in source:
                    _fit_members(source, f"{source_location}.fit_members")


def _fit_members(source, location):
    rows = _sequence(source["fit_members"], location)
    scan = source.get("scan")
    identities = set()
    for value in rows:
        member = _mapping(value, location)
        kind, plane = member.get("kind"), member.get("plane_id")
        if kind not in ("mark", "pick") or scan is None or member.get("scan") != scan:
            raise ValueError(f"{location}: expected Mark or Pick sources from the fit's scan")
        if (kind == "mark" and (type(plane) is not int or plane < 0)) or (kind == "pick" and plane is not None):
            raise ValueError(f"{location}: invalid Plane ID for a {kind} source")
        identities.add((kind, plane))
    if len(rows) < 2 or len(identities) != len(rows):
        raise ValueError(f"{location}: expected two or more distinct sources")


def _assembly_uncertainty(entry, size, location):
    if "uncertainty" not in entry:
        return
    location += ".uncertainty"
    components = _mapping(entry["uncertainty"], location)
    missing = _REQUIRED_ASSEMBLY_COMPONENTS - components.keys()
    if missing:
        raise ValueError(f"{location}: missing covariance for {', '.join(sorted(missing))}")
    for name, part in components.items():
        field = f"{location}.{name}"
        if name not in ASSEMBLY_COMPONENTS or _mapping(part, field).keys() != {"covariance"}:
            raise ValueError(f"{field}: expected an uncertainty component with covariance")
        matrix = part["covariance"]
        _covariance_matrix(matrix, size, f"{field}.covariance")
    combined = components["combined"]["covariance"]
    parts = [part["covariance"] for name, part in components.items() if name != "combined"]
    _validate_covariance_sum(combined, parts, f"{location}.combined.covariance")


def _validate_covariance_sum(combined, parts, location):
    """Compare every element against the sum of the propagated contributions."""
    # An earlier result may have accumulated the summands in any order.
    # Bound their additions and the final correctly rounded reference sum.
    operations = len(parts)
    error = operations * np.finfo(np.float64).eps / (2 - operations * np.finfo(np.float64).eps)
    for i, row in enumerate(combined):
        for j, observed in enumerate(row):
            values = [float(part[i][j]) for part in parts]
            scale = max(map(abs, values))
            if scale == 0:
                matches = observed == 0
            else:
                scaled = [value / scale for value in values]
                try:
                    expected = fsum(values)
                except OverflowError:
                    expected = fsum(scaled) * scale
                bound = error * fsum(map(abs, scaled)) * scale
                matches = abs(observed - expected) <= bound
            if not matches:
                raise ValueError(f"{location}: does not equal the sum of the contributions")


def _measurement_unit(entry, location):
    operation = entry.get("op")
    _text(operation, f"{location}.op")
    if operation not in MEASURE_OPERAND_FIELDS:
        raise ValueError(f"{location}.op: unknown measurement {operation!r}")
    unit = "mm" if operation.startswith("distance_") else "deg"
    if entry["unit"] != unit:
        raise ValueError(f"{location}.unit: expected {unit!r} for {operation}")


def _assembly(body):
    assembly = _mapping(body.get("assembly"), "assembly")
    for field, size in (("planes", 4), ("lines", 6), ("points", 3)):
        location = f"assembly.{field}"
        for identity, row in _mapping(assembly.get(field), location).items():
            item = f"{location}.{identity}"
            _assembly_uncertainty(_mapping(row, item), size, item)
    for field in ("aligned", "frame"):
        if assembly.get(field) is not None:
            _mapping(assembly[field], f"assembly.{field}")
    _sequence(assembly.get("warnings"), "assembly.warnings")
    recipe = _mapping(assembly.get("recipe"), "assembly.recipe")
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
        _measurement_unit(entry, location)
        _assembly_uncertainty(entry, 1, location)


def validate_survey_record(body, identity):
    """Check the result identity and the structure of a complete saved measurement."""
    _text(body.get("solution_id"), "solution_id")
    if body["solution_id"] != identity:
        raise ValueError(f"solution_id: expected {identity!r}")
    _text(body.get("frame"), "frame")
    if "photo_frame_version" in body:
        _text(body["photo_frame_version"], "photo_frame_version")
    _sequence(body.get("warnings"), "warnings")
    for index, sample in enumerate(_sequence(body.get("point_samples"), "point_samples")):
        location = f"point_samples[{index}]"
        row = _mapping(sample, location)
        for field in ("face", "source", "sha256_points"):
            _text(row.get(field), f"{location}.{field}")
    _faces(body)
    _comparisons(body)
    _assembly(body)
    validate_record_payload(MEASURE_RESULTS.name, body)
    return body


MEASURE_RESULTS = RecordFormat("cloudet.measure_results", 2)


def read_measurement_record(project, adjustment):
    """Read and validate a measurement stored for an adjustment."""
    record = read_record(result_path(project, adjustment), MEASURE_RESULTS)
    try:
        validate_survey_record(record["body"], adjustment)
    except ValueError as error:
        raise InvalidMeasurement(str(error)) from error
    return record


def read_saved_measurement(project, adjustment):
    """Read the saved result available when an operation is recorded."""
    if adjustment is None:
        return None
    try:
        return read_measurement_record(project, adjustment)
    except (OSError, ValueError):
        return None
