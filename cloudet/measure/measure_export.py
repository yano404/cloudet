"""Write the selected measured dimensions and constructions for a reader."""

from pathlib import Path
import re

import cloudet
from cloudet.data.exports import write_export
from cloudet.data.files import project_reader
from cloudet.data.registration_files import load_registration
from cloudet.data.solutions import load_solutions
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.frame import is_aligned_id
from cloudet.measure.measure_records import load_active_survey, read_recorded_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.ops import RECIPE_OPERAND_KEYS
from cloudet.measure.survey_solution import displayed_adjustment_id
from cloudet.register.solution_store import solution_label, solution_names


ONE_SCAN_LIMIT_UM = 100.  # Maximum uncertainty of a distance measured within one scan.
ACROSS_SCAN_LIMIT_UM = 200.  # Maximum uncertainty of a distance spanning scans in the photo frame.


def _solution(project, record):
    identity = record.solution.identity
    names = solution_names(project)
    solution = next((entry for entry in load_solutions(project) if entry.extra.get("adjustment_id") == identity), None)
    initial = load_registration(project)
    active = displayed_adjustment_id(project, initial, None)
    suffix = record.solution.suffix if identity != active else ""
    if suffix is None and solution is not None:
        suffix = solution.id
    registration = initial if suffix == "" else load_registration(project, suffix) if suffix is not None else None
    label = solution_label(solution.id, names) if solution is not None else identity
    solved_at = (registration or {}).get("created") or (solution.created if solution is not None else None)
    return {"name": label, "adjustment_id": identity, "solved_at": solved_at}, registration


def default_measure_export_name(project, result):
    """Name a new export after the project and its measured solution."""
    solution, _ = _solution(project, result)
    prefix = f"{Path(project).name}_{solution['name']}"
    return re.sub(r"[/\\\x00-\x1f]", "_", prefix) + "_measure.json"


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


def _export_body(project, record, selected):
    rows = _selected_rows(record, selected)
    solution, registration = _solution(project, record)
    coverage = _MeasurementCoverage(record.body)
    dimensions, constructions = [], []
    warnings = list(dict.fromkeys((*record.body["warnings"], *record.body["assembly"]["warnings"])))
    if registration is not None and registration.get("converged") is False:
        warnings.append("The adjustment did not converge.")
    for row in rows:
        values = _result_values(row)
        if row.measurement:
            scope = coverage.scope(row.identity)
            dimensions.append({**values, "between": list(row.sources), "value": row.values[0], "unit": row.unit,
                               "requirement": _requirement(row, scope, record.body["frame"])})
        else:
            constructions.append({**values, **row.geometry})
        if "combined" not in row.uncertainty:
            warnings.append(f"{row.name}: no combined uncertainty is available.")
    frame = {"kind": record.body["frame"]}
    reference = (registration or {}).get("reference") or {}
    if record.body["frame"] != "photogrammetry" and reference.get("scan"):
        frame["scan"] = reference["scan"]
    return {"project": Path(project).name, "solution": solution, "frame": frame,
            "units": {"length": "mm", "angle": "°", "position_sigma": "µm", "angle_sigma": "µrad"},
            "cloudet_version": cloudet.__version__, "warnings": warnings,
            "measurements": dimensions, "constructions": constructions}


def export_measure(project, destination, *, solution="", chosen=None, expected=None):
    """Export the displayed saved results without changing the project records."""
    root = Path(project).resolve(strict=True)
    target = Path(destination).resolve()
    with project_reader(root):
        record = read_recorded_survey(root, solution) if solution else load_active_survey(root)
        if record is None:
            raise InvalidMeasurement("Measure this solution before exporting it.")
        if not record.is_current or (expected is not None and expected != record):
            raise InvalidMeasurement("The measured inputs changed. Measure the current faces and export again.")
        reserved = {root / entry["path"] for entry in record.inputs}
        if target.is_relative_to(root / "objects" / "measure_results") or any(target == file.resolve() for file in reserved):
            raise InvalidMeasurement("Choose a file outside the records used by Measure.")
        body = _export_body(root, record, chosen)
    return write_export(destination, "measure", body)
