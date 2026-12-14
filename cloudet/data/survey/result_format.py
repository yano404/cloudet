"""The saved Measure result payload consumed by display and comparison."""

from numbers import Real

from cloudet.data.record_validation import validate_record_payload
from cloudet.data.records import RecordFormat

from cloudet.data.survey.investigations import Investigation


_INVESTIGATION_CODES = frozenset(reason.value for reason in Investigation)

# These strings are part of the earlier file format, independent of current display text.
_V1_INVESTIGATION_MESSAGES = {
    "Review the flagged photo points before excluding or moving them.": Investigation.PHOTO_POINTS,
    "Review the photo assignments and the face boundaries.": Investigation.PHOTO_ASSIGNMENTS,
    "Check the regions and assignments. If the regions differ, split the face with Pick.": Investigation.REGIONS,
    "Open {scan} in Register and check this face's assignment.": Investigation.REGISTER,
    "comparison unavailable": Investigation.UNAVAILABLE,
    "tilt not checked (one source)": Investigation.ONE_SOURCE,
}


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


def _covariance(value, location):
    if value is not None:
        for component, matrix in _mapping(value, location).items():
            if matrix is not None:
                _matrix(matrix, 3, 3, f"{location}.{component}")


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
        _covariance(face.get("covariance"), f"{location}.covariance")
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


def _upgrade_investigations(body):
    """Translate only the wording used by the earlier Measure result format."""
    faces = _mapping(body.get("faces"), "faces")
    for face_id, rows in _mapping(body.get("comparisons"), "comparisons").items():
        location = f"comparisons.{face_id}"
        face = _mapping(faces.get(face_id), f"faces.{face_id}")
        sources = _sequence(face.get("sources", ()), f"faces.{face_id}.sources")
        for index, (row, source) in enumerate(zip(_sequence(rows, location), sources)):
            row = _mapping(row, f"{location}[{index}]")
            scan = _mapping(source, f"faces.{face_id}.sources[{index}]").get("scan")
            advice = row.get("advice", "")
            reason = next((value for wording, value in _V1_INVESTIGATION_MESSAGES.items()
                           if advice == wording.format(scan=scan)), None)
            row["investigation"] = reason.value if reason is not None else None
            if reason is not None:
                row.pop("advice", None)
    return body


MEASURE_RESULTS = RecordFormat("cloudet.measure_results", 2, previous_versions={1: _upgrade_investigations})
