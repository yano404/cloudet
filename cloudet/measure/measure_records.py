"""Store and compare the results indexed by their solved adjustment."""

from dataclasses import asdict, dataclass, field, replace
from os.path import abspath
from pathlib import Path

import numpy as np

from cloudet.core.plane import Plane
from cloudet.data.face_acquisition import AcquisitionIndex, face_acquisition_path, read_acquisition_index
from cloudet.data.operations.find_history import automatic_find_block, FIND_SELECTION_CHANGED
from cloudet.data.operations.operation_history import OperationHistory, OperationHistoryChanged, read_operation_history
from cloudet.data.survey.paths import SURVEY_RECIPE, result_path
from cloudet.data.survey.point_inputs import (
    POINT_FILES_CHANGED, point_placement, point_receipt_matches, survey_point_receipt,
)
from cloudet.data.files import capture_reads, project_reader, project_writer, track_publications
from cloudet.data.input_versions import measurement_version_changes, require_measurement_value_versions
from cloudet.data.object_storage import load_object_listing
from cloudet.data.pose_files import lone_scan, read_project_pose_snapshot
from cloudet.data.project_updates import project_update
from cloudet.data.records import InvalidRecord, write_record
from cloudet.data.registration_files import load_registration
from cloudet.measure.acquisition_inputs import acquisition_find_selection_changed
from cloudet.data.survey.export_preferences import (
    ExportPreferences, export_preferences_path, read_export_preferences, revised_export_preferences, write_export_preferences,
)
from cloudet.data.survey.recipe_operations import recipe_projection_differs, replay_recipe
from cloudet.data.survey.recipe_record import read_recipe_record
from cloudet.data.survey.result_sources import recorded_row_sources, selected_recipe_name
from cloudet.core.block_plane_fit import FaceChart, MIN_NORMAL_PROJECTION
from cloudet.measure.export_selection import eligible_export_rows, export_preferences
from cloudet.measure.face_selection_frame import FaceSelectionFrame
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.face_covariance import covariance_parts_of_source, face_standard_errors
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.data.survey.result_format import MEASURE_RESULTS, read_measurement_record, validate_survey_record
from cloudet.measure.survey_solution import (
    SurveySolution, identify_adjustment, recorded_photogrammetry_frame, resolve_survey_solution,
)


@dataclass(frozen=True)
class RecordedFace:
    """A saved fit with its source labels, geometry and uncertainty terms."""

    identity: str
    plane: Plane | None
    chart: FaceChart | None
    covariance: dict
    warnings: tuple[str, ...]
    sources: tuple[str, ...]
    assumed_error_mm: float | None

    @property
    def selection_frame(self):
        """Use the display and edit coordinates of this fitted result."""
        return None if self.plane is None or self.chart is None else FaceSelectionFrame.at(self.plane, self.chart)

    def standard_errors(self, component):
        """Return one saved component in µm and µrad."""
        return face_standard_errors(self.covariance.get(component))


@dataclass(frozen=True)
class RecordedSurvey:
    """A validated result with the versions needed to relate it to its inputs."""

    solution: SurveySolution
    body: dict
    inputs: tuple[dict, ...]
    outdated_inputs: tuple[str, ...] = ()
    row_sources: dict = field(default_factory=dict)
    export_preferences: ExportPreferences | None = None
    outdated_paths: tuple[str, ...] = field(default=(), compare=False)

    @property
    def recipe_selection(self):
        """Identify the originally selected recipe file."""
        return selected_recipe_name(self.inputs)

    @property
    def is_current(self):
        """Whether the recorded input versions still match the project."""
        return not self.outdated_inputs

    def face(self, identity) -> RecordedFace | None:
        """Return the saved geometry and uncertainty for one face."""
        record = self.body["faces"].get(identity)
        if record is None:
            return None
        plane_row, chart_row = record.get("plane"), record.get("chart")
        plane = Plane(np.asarray(plane_row[:3]), plane_row[3]) if plane_row is not None else None
        chart = None if chart_row is None else FaceChart(
            np.asarray(chart_row["origin_xyz_mm"]), np.asarray(chart_row["normal_xyz"]), np.asarray(chart_row["axes"]),
        )
        return RecordedFace(identity, plane, chart, record.get("covariance") or {}, tuple(record["warnings"]),
                            tuple(source["label"] for source in record.get("sources", ())),
                            record.get("assumed_error_mm"))


def has_recorded_survey(project, solution_id):
    """Check whether a solution already has a survey result."""
    return result_path(project, solution_id).is_file()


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
         "covariance": _as_covariances(covariance_parts_of_source(source, shared)),
         **({"fit_members": [{"kind": member.kind, "scan": member.scan, "plane_id": member.plane_id}
                              for member in source.members]} if source.members else {}),
         **({"outline_xyz_mm": source.outline.tolist()} if source.outline is not None else {})}
        for source in face.sources
    ]
    if face.value is not None:
        plane = chart.plane(face.value)
        anchor = chart.origin + face.value[0] * chart.normal
        record.update(plane=plane.as_array().tolist(), anchor_xyz_mm=anchor.tolist(),
                      covariance=_as_covariances(face.covariance))
    return record


def save_measure_results(project, solution, body, reads: SurveyReadSet, *, sources, initial_preferences=None):
    """Publish all outputs for one solution in a single record with the input bytes' digests."""
    path = result_path(project, solution.identity)
    validate_survey_record(body, solution.identity)
    inputs = reads.measurement_inputs()
    for entry in inputs:
        if "recipe_selection" in entry:
            entry["row_sources"] = {identity: list(source) for identity, source in sources.items()}
    targets = (path,) if initial_preferences is None else (path, export_preferences_path(project))

    def recheck(_staged, destination):
        if destination in targets:
            reads.require_current()

    with project_update(project, targets), track_publications(recheck):
        if initial_preferences is not None:
            write_export_preferences(project, solution.identity, initial_preferences)
        return write_record(path, MEASURE_RESULTS, body, root=project, inputs=inputs)


def save_survey_export(project, expected, marked):
    """Save choices for the active result without rewriting the calculation."""
    with project_writer(project):
        current = load_active_survey(project)
        if current is None or not current.is_current or current != expected:
            raise InvalidMeasurement("The measured inputs changed. Open Build again before marking the result.")
        if marked:
            eligible_export_rows(current, marked)
        preferences = revised_export_preferences(current, marked, export_preferences(current))
        write_export_preferences(project, current.solution.identity, preferences)
        return replace(current, export_preferences=preferences)


def survey_record_values(measured, comparisons, assembly):
    """Format the measured geometry for either a saved result or a read-only view."""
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
    if measured.photo_frame_version is not None:
        body["photo_frame_version"] = measured.photo_frame_version
    return body


def read_recorded_survey(project, selection, *, validate_current=False) -> RecordedSurvey:
    """Load a selected result, optionally checking that its inputs still apply."""
    with project_reader(project):
        solution = selection if isinstance(selection, SurveySolution) else resolve_survey_solution(project, selection)
        record = _read_measure_record(project, solution)
        return _check_survey(project, record).record if validate_current else record


def load_active_survey(project) -> RecordedSurvey | None:
    """Look up the active result and check the versions it was calculated from."""
    return read_active_survey(project).record


@dataclass(frozen=True)
class ActiveSurvey:
    """The saved fit and any reason its active Find prevents an automatic refit."""

    record: RecordedSurvey | None
    refit_block: str = ""


_FIND_HISTORY_UNREADABLE = "Operation history could not be read."
_FIND_INDEX_UNREADABLE = "Saved Find results could not be read."


@dataclass(frozen=True)
class _FindSelection:
    history: OperationHistory | None
    index: AcquisitionIndex | None
    refit_block: str = ""


def read_active_survey(project) -> ActiveSurvey:
    """Read the fit and the automatic refit decision from the same project state."""
    with project_reader(project):
        registration = load_registration(project)
        if registration is None:
            if lone_scan(project) is None:
                return ActiveSurvey(None)
            registration = read_project_pose_snapshot(project).registration
        solution = identify_adjustment(project, "", registration)
        find = _read_find_selection(project, solution.identity)
        if not result_path(project, solution.identity).is_file():
            return ActiveSurvey(None, find.refit_block)
        record = _read_measure_record(project, solution)
        return _check_survey(project, record, registration=registration, find=find)


def _check_survey(project, record, *, registration=None, find=None):
    if find is None:
        find = _read_find_selection(project, record.solution.identity)
    changed, cloud_block, paths = _changed_inputs(project, record, registration=registration, find_index=find.index)
    refit_block = find.refit_block
    if refit_block == _FIND_HISTORY_UNREADABLE:
        return ActiveSurvey(replace(record, outdated_inputs=(*changed, refit_block), outdated_paths=paths),
                            cloud_block or refit_block)
    try:
        if reason := _saved_find_change(project, record, find, changed):
            changed = (*changed, reason)
        if not changed and _saved_build_recipe_changed(project, record, find.history):
            changed = ("Build steps changed",)
    except (OSError, InvalidRecord, OperationHistoryChanged):
        changed = (*changed, _FIND_HISTORY_UNREADABLE)
        refit_block = refit_block or _FIND_HISTORY_UNREADABLE
    return ActiveSurvey(replace(record, outdated_inputs=changed, outdated_paths=paths), cloud_block or refit_block)


def _saved_build_recipe_changed(project, record, history):
    selected = next((version["recipe_selection"] for version in record.inputs if "recipe_selection" in version), None)
    if selected != SURVEY_RECIPE.as_posix():
        return False
    if history is None:
        recipe = Path(project) / SURVEY_RECIPE
        if recipe.is_file() and any(entry["role"] == "operations" for entry in read_recipe_record(recipe)["inputs"]):
            raise OperationHistoryChanged("The saved recipe refers to a missing operation history.")
        return False
    objects = load_object_listing(project)
    faces = set() if objects is None else {face.id for _, face in objects.faces()}
    replayed = replay_recipe(history, faces)
    if not replayed.outcomes or not replayed.state.get("faces"):
        return False
    previous = record.body["assembly"]["recipe"]
    return recipe_projection_differs(previous, replayed.state)


def _saved_find_change(project, record, selection, changed):
    adjustment = record.solution.identity
    path = face_acquisition_path(project, adjustment).relative_to(project).as_posix()
    if not any(entry.get("path") == path and entry.get("present", True) for entry in record.inputs):
        return ""
    if selection.index is not None and selection.refit_block:
        return selection.refit_block
    if Path(path).name in changed:
        return ""
    if selection.index is None:
        return _FIND_INDEX_UNREADABLE
    return FIND_SELECTION_CHANGED if acquisition_find_selection_changed(selection.history, selection.index.acquisition) else ""


def active_find_refit_block(project, adjustment):
    """Check the current acquisition key without reading a measured result or point cloud."""
    return _read_find_selection(project, adjustment).refit_block


def _read_find_selection(project, adjustment):
    with project_reader(project), capture_reads(isolated=True):
        try:
            history = read_operation_history(project)
        except (OSError, InvalidRecord, OperationHistoryChanged):
            return _FindSelection(None, None, _FIND_HISTORY_UNREADABLE)
        try:
            index = read_acquisition_index(project, adjustment)
        except (OSError, InvalidRecord):
            return _FindSelection(history, None, _FIND_INDEX_UNREADABLE)
    if index is None:
        return _FindSelection(history, None)
    acquisition = index.acquisition
    if history is None and acquisition.derived_find_version is not None:
        return _FindSelection(None, index, _FIND_HISTORY_UNREADABLE)
    return _FindSelection(history, index, automatic_find_block(history, adjustment, acquisition.result_key))


def _changed_inputs(project, record, *, registration, find_index):
    inputs = record.inputs
    if not inputs:
        missing = "input versions were not recorded"
        return (missing,), missing, ()
    root = Path(project).resolve()
    paths = set(measurement_version_changes(root, inputs))
    changed = {Path(path).name for path in paths}
    recorded_find = find_index if "face_acquisition.json" not in changed else None
    cloud_block = ""
    try:
        if not _measurement_point_files_match(root, record, registration, recorded_find):
            changed.add(POINT_FILES_CHANGED)
    except InvalidRecord as error:
        cloud_block = str(error)
        changed.add(cloud_block)
    for version in inputs:
        if "recipe_selection" in version:
            selected = root / version["recipe_selection"]
            try:
                unchanged = selected.resolve() == Path(abspath(root / version["path"]))
            except (OSError, RuntimeError):
                unchanged = False
            if not unchanged:
                changed.add(selected.name)
                paths.add(version["recipe_selection"])
    return tuple(sorted(changed)), cloud_block, tuple(sorted(paths))


def _measurement_point_files_match(root, record, registration, find_index):
    """Check the saved sources, keeping invalid point evidence distinct from changed files."""
    inputs = record.inputs
    acquisition = face_acquisition_path(root, record.solution.identity).relative_to(root).as_posix()
    acquired = any(entry["path"] == acquisition and entry.get("present", True) for entry in inputs)
    measured = {source["scan"] for face in record.body["faces"].values() for source in face.get("sources", ())
                if source.get("scan") is not None}
    receipt = survey_point_receipt(inputs, required=acquired or bool(measured))
    if receipt is None:
        return True
    placed = point_placement(root, record.solution.suffix, registration=registration)
    used_find = acquired and find_index is not None and any(
        entry.get("sources") for face, entry in find_index.entries.items() if face in record.body["faces"])
    return point_receipt_matches(root, receipt, required=measured, placed=placed, all_placed=used_find)


def _read_measure_record(project, solution):
    try:
        document = read_measurement_record(project, solution.identity)
    except FileNotFoundError:
        raise InvalidMeasurement(f"no Measure result for {solution.identity!r}; measure that solution first") from None
    try:
        body = document["body"]
        inputs = tuple(document["inputs"])
        require_measurement_value_versions(inputs)
        record = RecordedSurvey(solution, body, inputs)
        with capture_reads(isolated=True):
            choices = read_export_preferences(project, solution.identity)
            if choices is None and body["assembly"]["recipe"].get("export") is not None:
                raise InvalidMeasurement("The saved export choices use an unsupported format.")
            sources = recorded_row_sources(project, record.body, record.inputs)
        return replace(record, row_sources=sources, export_preferences=choices)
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
        first_record = read_recorded_survey(project, first)
        second_record = read_recorded_survey(project, second)
    before, after = first_record.body, second_record.body
    version = recorded_photogrammetry_frame(first_record)
    shared_photo_frame = version is not None and version == recorded_photogrammetry_frame(second_record)
    notes = ["Δ 1σ unavailable: the two solutions' covariance with each other is not saved."]
    differences = []
    if shared_photo_frame:
        for key in sorted(before["faces"].keys() | after["faces"].keys()):
            delta = _face_delta(before["faces"].get(key, {}), after["faces"].get(key, {}))
            differences.append((f"face {key}", delta, "mm"))
    elif before["frame"] == after["frame"] == "photogrammetry":
        notes.append("A shared photogrammetry frame could not be verified. Absolute face positions are not compared.")
    else:
        notes.append("laser only — for diagnosis. Absolute face positions are not compared.")
    left, right = before["assembly"], after["assembly"]
    reason = _incompatible_assemblies(before, after, shared_photo_frame)
    if reason:
        notes.append(reason)
    else:
        left_values, right_values = ({row["id"]: row for row in item["measurements"]} for item in (left, right))
        for key in sorted(left_values.keys() | right_values.keys()):
            a, b = left_values.get(key), right_values.get(key)
            unit = (a or b)["unit"]
            delta = b["value"] - a["value"] if a and b and a["unit"] == b["unit"] else None
            differences.append((f"measurement {key}", delta, unit))
    return before["solution_id"], after["solution_id"], tuple(differences), tuple(notes)


def _incompatible_assemblies(before, after, shared_photo_frame):
    """Explain when two saved recipes do not define comparable quantities."""
    first, second = (body["assembly"]["recipe"] for body in (before, after))
    if {key: value for key, value in first.items() if key != "export"} != {
        key: value for key, value in second.items() if key != "export"
    }:
        return "The saved recipes differ."
    frames_differ = before["frame"] != after["frame"]
    if before["frame"] == after["frame"] == "photogrammetry":
        frames_differ = not shared_photo_frame
    if frames_differ and any(step.get("through") is not None for step in first.get("construct", ())):
        return "A shared survey frame could not be verified."
    return ""
