"""Store and compare the results indexed by their solved adjustment."""

from dataclasses import asdict
from pathlib import Path
import re

import numpy as np

from cloudet.data.files import capture_reads, project_reader, track_publications
from cloudet.data.records import read_record, write_record
from cloudet.data.registration_files import load_registration
from cloudet.measure.face_block_fit import MIN_NORMAL_PROJECTION
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.face_covariance import covariance_parts_of_source
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_record_format import MEASURE_RESULTS, validate_survey_record
from cloudet.measure.survey_solution import SurveySolution, adjustment_suffix, identify_adjustment

RESULT_ID = re.compile(r"[A-Za-z0-9_-]+")


def _results_path(project, solution_id):
    if not isinstance(solution_id, str) or RESULT_ID.fullmatch(solution_id) is None:
        raise ValueError(f"invalid solution ID {solution_id!r}")
    return Path(project) / "objects" / "measure_results" / f"{solution_id}.json"


def _as_covariances(parts):
    if parts is None:
        return None
    return {key: None if value is None else value.tolist() for key, value in parts.items()}


def _face_record(face, owner, shared):
    record = {"name": face.name, "object": owner, "warnings": list(face.warnings)}
    if face.assumed_error_mm is not None:
        record["assumed_error_mm"] = face.assumed_error_mm
    if face.chart is None:
        return record
    chart = face.chart
    record["chart"] = {"origin_xyz_mm": chart.origin.tolist(), "normal_xyz": chart.normal.tolist(),
                       "axes": chart.axes.tolist()}
    record["sources"] = [
        {"label": source.label, "scan": source.scan, "parameters": source.value.tolist(), "blocks": source.blocks,
         "covariance": _as_covariances(covariance_parts_of_source(source, shared))}
        for source in face.sources
    ]
    if face.value is not None:
        plane = chart.plane(face.value)
        anchor = chart.origin + face.value[0] * chart.normal
        record.update(plane=plane.as_array().tolist(), anchor_xyz_mm=anchor.tolist(),
                      covariance=_as_covariances(face.covariance))
    return record


def save_measure_results(project, measured, comparisons, assembly, reads: SurveyReadSet):
    """Publish all outputs for one solution in a single record with the input bytes' digests."""
    body = {
        "solution_id": measured.solution_id,
        "frame": measured.frame,
        "warnings": list(measured.warnings),
        "point_samples": list(measured.point_samples),
        "faces": {face.face_id: _face_record(face, measured.owners[face.face_id], measured.shared)
                  for face in measured.faces},
        "comparisons": {face.face_id: [asdict(source) for source in sources] for face, sources in comparisons},
        "assembly": asdict(assembly),
    }
    path = _results_path(project, measured.solution.identity)
    validate_survey_record(body, measured.solution.identity)
    with track_publications(lambda _staged, _destination: reads.require_current()):
        return write_record(path, MEASURE_RESULTS, body, root=project, inputs=reads.provenance())


def select_recorded_solution(project, selection):
    """Select a Measure result by its identity or the name of its adjustment."""
    if RESULT_ID.fullmatch(selection) and _results_path(project, selection).is_file():
        return SurveySolution(selection, None)
    suffix = adjustment_suffix(project, selection)
    with capture_reads() as reads:
        registration = load_registration(project, suffix)
        if registration is None:
            raise InvalidMeasurement(f"no Measure result for {selection!r}; measure that solution first")
        return identify_adjustment(project, suffix, registration, reads)


def read_measure_result(project, solution: SurveySolution):
    """Load the record for the selected result identity."""
    try:
        body = read_record(_results_path(project, solution.identity), MEASURE_RESULTS)["body"]
    except FileNotFoundError:
        raise InvalidMeasurement(f"no Measure result for {solution.identity!r}; measure that solution first") from None
    try:
        return validate_survey_record(body, solution.identity)
    except ValueError as error:
        raise InvalidMeasurement(str(error)) from error


def _face_delta(before, after):
    if "plane" not in before or "plane" not in after:
        return None
    left, right = np.asarray(before["plane"]), np.asarray(after["plane"])
    separation = right[:3] @ left[:3]
    if abs(separation) < MIN_NORMAL_PROJECTION:
        return None
    return -float((right[:3] @ before["anchor_xyz_mm"] + right[3]) / separation)


def compare_measure_results(project, first, second):
    """Compare physical deltas without assuming the solutions are independent."""
    with project_reader(project):
        before = read_measure_result(project, select_recorded_solution(project, first))
        after = read_measure_result(project, select_recorded_solution(project, second))
    notes = ["Δ 1σ unavailable: the two solutions' covariance with each other is not saved."]
    same_frame = before["frame"] == after["frame"]
    differences = []
    if same_frame and before["frame"] == "photogrammetry":
        for key in sorted(before["faces"].keys() | after["faces"].keys()):
            delta = _face_delta(before["faces"].get(key, {}), after["faces"].get(key, {}))
            differences.append((f"face {key}", delta, "mm"))
    else:
        notes.append("laser only — for diagnosis. Absolute face positions are not compared.")
    left, right = before["assembly"], after["assembly"]
    if left["recipe"] != right["recipe"]:
        notes.append("The assembly recipes differ. Assembly measurements are not compared.")
    elif not same_frame and any(step.get("through") is not None for step in left["recipe"].get("construct", ())):
        notes.append("The recipe uses survey coordinates and the frames differ. Assembly measurements are not compared.")
    else:
        left_values, right_values = ({row["id"]: row for row in item["measurements"]} for item in (left, right))
        for key in sorted(left_values.keys() | right_values.keys()):
            a, b = left_values.get(key), right_values.get(key)
            unit = (a or b)["unit"]
            delta = b["value"] - a["value"] if a and b and a["unit"] == b["unit"] else None
            differences.append((f"measurement {key}", delta, unit))
    return before["solution_id"], after["solution_id"], tuple(differences), tuple(notes)
