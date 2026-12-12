"""Write the selected measured dimensions and constructions for a reader."""

from pathlib import Path

import cloudet
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.exports import check_export_destination, write_export
from cloudet.data.files import project_reader
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.registration_files import load_registration
from cloudet.data.solutions import load_solutions
from cloudet.data.schema import RECIPE_VERSION
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.frame import is_aligned_id
from cloudet.measure.measure_records import load_active_survey, read_recorded_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.ops import RECIPE_OPERAND_KEYS
from cloudet.register.solution_store import solution_label, solution_names


ONE_SCAN_LIMIT_UM = 100.  # Maximum uncertainty of a distance measured within one scan.
ACROSS_SCAN_LIMIT_UM = 200.  # Maximum uncertainty of a distance spanning scans in the photo frame.


def _solution(project, record):
    identity = record.solution.identity
    names = solution_names(project)
    solution = next((entry for entry in load_solutions(project) if entry.extra.get("adjustment_id") == identity), None)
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
        if len(scans) == 1 and not photo:
            return "one_scan"
        if len(scans) > 1:
            return "across_scans"
        if scans and photo:
            return "scan_and_photogrammetry"
        return "photogrammetry_only" if photo else "unknown"


def _requirement(row, scope, measured_frame):
    if row.kind != "distance":
        return {"status": "not_applicable"}
    limit = ONE_SCAN_LIMIT_UM if scope == "one_scan" else (
        ACROSS_SCAN_LIMIT_UM if scope == "across_scans" and measured_frame == "photogrammetry" else None
    )
    if limit is None:
        return {"scope": scope, "status": "not_evaluated"}
    sigma = row.uncertainty.get("combined")
    status = "unavailable" if sigma is None else "meets" if sigma[0] < limit else "exceeds"
    return {"scope": scope, "status": status, "limit_um": limit}


def export_choices(record):
    """List evaluated quantities that may be marked for export."""
    return assembly_rows(record, include_helpers=True)


def _selected_rows(record, chosen):
    available = {row.identity: row for row in export_choices(record)}
    if chosen is None:
        chosen = record.body["assembly"]["recipe"].get("export") or ()
    if not chosen:
        return tuple(row for row in available.values() if row.measurement)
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
    return {row.identity: _requirement(row, coverage.scope(row.identity), record.body["frame"])
            for row in rows if row.measurement}


def _geometry_body(project, record, rows, *, aligned):
    assembly = record.body["assembly"]
    groups = {kind: {} for kind in ("planes", "lines", "points")}
    selected = {row.identity: row for row in rows}
    for category, values in groups.items():
        for identity, saved in assembly[category].items():
            if identity in selected:
                values[identity] = {**saved, **_result_values(selected[identity])}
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
    return body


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
        record = read_recorded_survey(root, solution) if solution else load_active_survey(root)
        if record is None:
            raise InvalidMeasurement("Measure this solution before exporting it.")
        if not record.is_current or (expected is not None and expected != record):
            raise InvalidMeasurement("The measured inputs changed. Measure the current faces and export again.")
        protected = tuple(root / entry["path"] for entry in record.inputs)
        summary = geometry_summary_path(destination)
        complete_target = check_export_destination(destination, "measure", root, protected)
        summary_target = check_export_destination(summary, "geometry_summary", root, protected)
        if summary_target == complete_target:
            raise InvalidMeasurement("Choose different paths for the geometry and its summary.")
        rows = _selected_rows(record, chosen)
        body = _geometry_body(root, record, rows, aligned=aligned)
        write_export(destination, "measure", body, project=root, protected=protected)
        write_export(summary, "geometry_summary", _summary(body), project=root, protected=protected)
        return Path(destination)
