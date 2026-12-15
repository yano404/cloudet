"""Write the selected measured dimensions and constructions for a reader."""

from pathlib import Path

import cloudet
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.exports import write_export_set
from cloudet.data.survey.paths import MEASURE_GEOMETRY_EXPORT
from cloudet.data.files import project_reader
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.registration_files import load_registration
from cloudet.data.solutions import load_solutions
from cloudet.data.schema import RECIPE_VERSION
from cloudet.measure.assembly_rows import assembly_rows, measured_face_rows
from cloudet.measure.frame import RigidFrame, transform_record
from cloudet.data.survey.frame_ids import is_aligned_id
from cloudet.measure.measure_records import load_active_survey, read_recorded_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.ops import RECIPE_OPERAND_KEYS
from cloudet.data.solution_catalogue import saved_solution_identity, solution_label, solution_names


ONE_SCAN_LIMIT_UM = 100.  # Maximum uncertainty of a distance measured within one scan.
BETWEEN_SOURCES_LIMIT_UM = 200.  # Maximum uncertainty across scans or between a scan and photogrammetry.


def _solution(project, record):
    identity = record.solution.identity
    names = solution_names(project)
    solution = next((entry for entry in load_solutions(project) if saved_solution_identity(project, entry) == identity), None)
    initial = load_registration(project)
    active = active_adjustment_id(project, initial)
    suffix = record.solution.suffix if identity != active else ""
    if suffix is None and solution is not None:
        suffix = solution.id
    registration = initial if suffix == "" else load_registration(project, suffix) if suffix is not None else None
    label = solution_label(solution.id, names) if solution is not None else identity
    solved_at = (registration or {}).get("created") or (solution.created if solution is not None else None)
    return {"name": label, "adjustment_id": identity, "solved_at": solved_at}, registration


GEOMETRY_EXPORT_NAME = "geometry.json"


class _MeasurementCoverage:
    """Trace the operands of a dimension to the sources used to fit its faces."""

    def __init__(self, body):
        self.faces = body["faces"]
        recipe = body["assembly"]["recipe"]
        self.bound = recipe.get("faces", {})
        self.operations = {step["id"]: step for step in (*recipe.get("construct", ()), *recipe.get("measures", ()))}
        self.frame = recipe.get("frame") or {}

    def scope(self, identity):
        """Describe how many scan and photogrammetry sources a quantity spans."""
        pending = [identity]
        visited, scans = set(), set()
        photo = False
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            if name in self.bound:
                face_id = self.bound[name].get("face_id")
                sources = self.faces.get(face_id, {}).get("sources", ())
                scans.update(row["scan"] for row in sources if row.get("scan") is not None)
                photo |= any(row.get("scan") is None for row in sources)
            elif is_aligned_id(name):
                pending.extend(self.frame[key] for key in ("axis", "origin", "yaw_line", "yaw_plane") if key in self.frame)
            elif name in self.operations:
                step = self.operations[name]
                pending.extend(step[key] for key in RECIPE_OPERAND_KEYS if key in step)
        if not scans:
            return "photogrammetry_only" if photo else "unknown"
        if photo:
            return "scan_and_photogrammetry"
        return "one_scan" if len(scans) == 1 else "across_scans"


def _requirement(row, scope):
    if row.kind != "distance":
        return {"status": "not_applicable"}
    limit = {"one_scan": ONE_SCAN_LIMIT_UM, "across_scans": BETWEEN_SOURCES_LIMIT_UM,
             "scan_and_photogrammetry": BETWEEN_SOURCES_LIMIT_UM}.get(scope)
    if limit is None:
        return {"scope": scope, "status": "not_evaluated"}
    sigma = row.uncertainty.get("combined")
    status = "unavailable" if sigma is None else "meets" if sigma[0] < limit else "exceeds"
    return {"scope": scope, "status": status, "limit_um": limit}


def export_choices(record):
    """List evaluated quantities that may be marked for export."""
    return measured_face_rows(record) + assembly_rows(record, include_helpers=True)


def _selected_rows(record, chosen):
    available = {row.identity: row for row in export_choices(record)}
    if chosen is None:
        chosen = record.body["assembly"]["recipe"].get("export")
    if chosen is None:
        return tuple(row for row in available.values() if row.measurement)
    if not chosen:
        raise InvalidMeasurement("Mark at least one measured quantity to export.")
    missing = sorted(set(chosen) - available.keys())
    if missing:
        raise InvalidMeasurement("No measured export item " + ", ".join(missing))
    return tuple(available[name] for name in dict.fromkeys(chosen))


def _result_values(row):
    values = {"name": row.name, "kind": row.kind,
              "uncertainty": {name: list(values) for name, values in row.uncertainty.items()},
              "uncertainty_units": list(row.sigma_units)}
    fields = {"plane": ("position", "largest_tilt"), "line": ("x", "y", "z", "largest_direction"),
              "point": ("x", "y", "z")}.get(row.kind)
    if fields is not None:
        values["uncertainty_fields"] = list(fields)
    if row.nominal:
        values["nominal"] = True
    return values


def measure_requirements(record, rows):
    """Compare recorded dimensional uncertainty with the survey requirements."""
    if record is None or not record.is_current:
        return {}
    coverage = _MeasurementCoverage(record.body)
    return {row.identity: _requirement(row, coverage.scope(row.identity))
            for row in rows if row.measurement}


def _geometry_body(project, record, rows, *, aligned):
    assembly = record.body["assembly"]
    groups = {kind: {} for kind in ("planes", "lines", "points")}
    selected = {row.identity: row for row in rows}
    for category, values in groups.items():
        for identity, saved in assembly[category].items():
            if identity in selected and selected[identity].face_id is None:
                values[identity] = {**saved, **_result_values(selected[identity])}
    measured = {row.identity: _measured_plane(record, row) for row in rows if row.face_id is not None}
    groups["planes"].update(measured)
    requirements = measure_requirements(record, rows)
    measures = []
    for saved in assembly["measurements"]:
        if saved["id"] in selected:
            row = selected[saved["id"]]
            measures.append({**saved, **_result_values(row), "requirement": requirements[row.identity]})
    solution, registration = _solution(project, record)
    frame = {"kind": record.body["frame"]}
    reference = (registration or {}).get("reference") or {}
    if frame["kind"] != "photogrammetry" and reference.get("scan"):
        frame["scan"] = reference["scan"]
    body = {"version": RECIPE_VERSION, "units": "mm", "source_project": Path(project).name,
            "recipe": assembly["recipe"], "export": list(selected), "solution": solution,
            "survey_frame": frame, "cloudet_version": cloudet.__version__,
            "warnings": list(dict.fromkeys((*record.body["warnings"], *assembly["warnings"]))),
            **groups, "measures": measures}
    if measured:
        body["uncertainty_frame"] = "survey"
    if registration is not None and registration.get("converged") is False:
        body["warnings"].append("The adjustment did not converge.")
    for row in rows:
        if "combined" not in row.uncertainty:
            body["warnings"].append(f"{row.name}: no combined uncertainty is available.")
    if aligned:
        if not assembly.get("aligned"):
            raise InvalidMeasurement("Align the view before requesting aligned-frame coordinates.")
        body["frame"] = assembly["frame"]
        body["aligned"] = {category: {identity: values[identity] for identity in group if identity in values}
                           for category, group in groups.items() for values in [assembly["aligned"][category]]}
        if measured:
            frame = RigidFrame(body["frame"]["origin_xyz"], body["frame"]["rotation"])
            body["aligned"]["planes"].update(
                (identity, _aligned_measured_plane(plane, frame)) for identity, plane in measured.items()
            )
    return body


def _measured_plane(record, row):
    face = record.body["faces"][row.face_id]
    return {**_result_values(row), "normal": face["plane"][:3], "d": face["plane"][3],
            "face_id": row.face_id, "uncertainty_origin_xyz_mm": face["anchor_xyz_mm"],
            "uncertainty_origin_frame": "survey"}


def _aligned_measured_plane(plane, frame):
    aligned = transform_record("plane", plane, frame)
    aligned["uncertainty_origin_xyz_mm"] = frame.apply_points(plane["uncertainty_origin_xyz_mm"]).tolist()
    aligned["uncertainty_origin_frame"] = "aligned"
    return aligned


def _summary(body):
    chosen = body.get("aligned") or body
    relevant = {"planes": ("normal", "d"), "lines": ("point", "direction"), "points": ("xyz",)}
    entities = {}
    for category, fields in relevant.items():
        entities[category] = {
            identity: {**{field: row[field] for field in fields},
                       **{key: body[category][identity][key] for key in ("name", "uncertainty", "uncertainty_units")}}
            for identity, row in chosen[category].items()
        }
    for identity, plane in entities["planes"].items():
        survey_plane = body["planes"][identity]
        if "face_id" in survey_plane:
            plane.update({key: survey_plane[key]
                          for key in ("face_id", "uncertainty_origin_xyz_mm", "uncertainty_origin_frame")})
    measures = [{key: row[key] for key in ("name", "value", "unit", "uncertainty", "uncertainty_units", "requirement")}
                for row in body["measures"]]
    return {"units": "mm", "frame": "aligned" if "aligned" in body else "survey", "uncertainty_frame": "survey",
            "solution": body["solution"], **entities, "measures": measures}


def geometry_summary_path(destination):
    """Name the compact companion to the complete geometry file."""
    path = Path(destination)
    return path.with_name(f"{path.stem}_summary.json")


def export_measure(project, destination, *, solution=ACTIVE_SOLUTION, chosen=None, expected=None, aligned=False):
    """Write the geometry and its summary from the same unchanged saved result."""
    root = Path(project).resolve(strict=True)
    with project_reader(root):
        record = (read_recorded_survey(root, solution, validate_current=True) if solution else load_active_survey(root))
        if record is None:
            raise InvalidMeasurement("Measure this solution before exporting it.")
        if not record.is_current or (expected is not None and expected != record):
            raise InvalidMeasurement("The measured inputs changed. Measure the current faces and export again.")
        protected = tuple(root / entry["path"] for entry in record.inputs)
        rows = _selected_rows(record, chosen)
        body = _geometry_body(root, record, rows, aligned=aligned)
    summary = geometry_summary_path(destination)
    write_export_set(((destination, MEASURE_GEOMETRY_EXPORT, body), (summary, "geometry_summary", _summary(body))),
                     project=root, protected=protected)
    return Path(destination)
