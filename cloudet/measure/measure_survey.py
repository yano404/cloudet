"""Read the project inputs of one Measure run and resolve the assigned face sources."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.core.pose_uncertainty import PoseCovariance, PoseStatus, twist_jacobian_point
from cloudet.core.se3 import skew, transform_rows
from cloudet.data.files import capture_reads, project_reader
from cloudet.data.markers import load_markers
from cloudet.data.object_storage import load_objects
from cloudet.data.photo_matches import load_matches
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.core.block_plane_fit import FaceChart, MIN_RELIABLE_BLOCKS, fit_block_plane
from cloudet.measure.compute_backend import measure_compute_backend
from cloudet.measure.face_covariance import FaceSourceEstimate, SharedFaceErrors, combine_face
from cloudet.measure.acquisition_scans import AcquisitionScans
from cloudet.measure.face_inputs import FaceInputAudit, measured_faces
from cloudet.measure.face_source_points import load_fit_points, points_digest
from cloudet.measure.adjusted_photogrammetry import resolve_adjusted_photogrammetry
from cloudet.measure.measure_photo import fit_photo_plane, photo_source, survey_photo_inputs
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_solution import (
    SurveySolution, identify_adjustment, photogrammetry_frame_version, resolve_survey_solution,
)


@dataclass(frozen=True)
class SurveyMeasurement:
    """Measured geometry and its provenance, in the coordinate frame of one solution."""

    solution: SurveySolution
    frame: str
    faces: tuple
    owners: dict
    shared: SharedFaceErrors
    reads: SurveyReadSet
    point_samples: tuple
    warnings: tuple[str, ...]
    photo_frame_version: str | None = None
    acquisition_notices: tuple[str, ...] = ()

    @property
    def solution_id(self) -> str:
        """The identity used to address the saved measurement."""
        return self.solution.identity

    def provenance(self):
        """Describe the versions of the inputs read for this measurement."""
        return self.reads.provenance()


@dataclass(frozen=True)
class _SurveyInputs:
    root: Path
    pose: PoseCovariance
    clouds: dict
    photo: object
    shared: SharedFaceErrors
    records: dict
    compute_backend: str


def _scan_source(sample, fitted, chart, inputs):
    local = fitted.chart
    pose = inputs.pose
    value, fit_map, by_center, by_normal = chart.project_chart(local)
    fit = None if fitted.covariance is None else fit_map @ fitted.covariance @ fit_map.T
    jacobian = np.zeros((3, inputs.shared.size))
    column = inputs.shared.scan_columns.get(sample.source_scan)
    if column is not None:
        jacobian[:, column:column + 6] = (by_center @ twist_jacobian_point(local.origin, pose.origin) +
                                         by_normal @ np.column_stack((-skew(local.normal), np.zeros((3, 3)))))
    members = sample.identities if len(sample.sources) > 1 else ()
    return FaceSourceEstimate(sample.fit_label, sample.source_scan, value, jacobian, fit, np.zeros((3, 3)), fitted.blocks,
                              outline=fitted.outline, members=members)


def _face_measurement(face, inputs, point_samples, owner, initial_warnings=()):
    warnings, fitted_sources = list(initial_warnings), []
    pose = inputs.pose
    placed = []
    for source in face.sources:
        if pose.transforms.get(source.scan) is None or pose.status(source.scan) is PoseStatus.ABSENT:
            warnings.append(f"{source.label()}: scan has no usable solved pose and covariance. Adjust again.")
        else:
            placed.append(source)
    samples = load_fit_points(inputs.root, placed, inputs.clouds, inputs.records,
                              lambda source, error: warnings.append(f"{source.label()}: {error}"))
    for sample in samples:
        label = sample.fit_label
        try:
            fitted = fit_block_plane(transform_rows(pose.transforms[sample.source_scan], sample.points),
                                     compute_backend=inputs.compute_backend)
        except CalculationRefused as error:
            warnings.append(f"{label}: {error}")
            continue
        point_samples.append({"face": face.id, "source": label, "sha256_points": points_digest(sample.points)})
        fitted_sources.append((sample, fitted))
        if fitted.blocks < MIN_RELIABLE_BLOCKS:
            warnings.append(f"{label}: few blocks ({fitted.blocks})")
        if fitted.covariance is None:
            warnings.append(f"{label}: fit uncertainty unavailable")

    photo = None
    if face.photo and face.sources and not fitted_sources:
        warnings.append("No assigned scan source is usable. Review the assignments before measuring.")
    elif face.photo and inputs.photo is not None:
        try:
            photo = fit_photo_plane(face, inputs.photo, inputs.pose.transforms, owner,
                                    compute_backend=inputs.compute_backend)
        except CalculationRefused as error:
            warnings.append(f"photogrammetry: {error}")
    elif face.photo:
        warnings.append("Photogrammetry is unavailable in this solution's frame.")

    centers = [fit.chart.origin for _, fit in fitted_sources]
    if photo is not None:
        centers.append(photo.center)
    if not centers:
        return combine_face(face, None, [], warnings or ["No assigned face source."], inputs.shared)
    normal = fitted_sources[0][1].chart.normal if fitted_sources else photo.normal
    chart = FaceChart.at(np.mean(centers, axis=0), normal)
    try:
        sources = [_scan_source(sample, fit, chart, inputs) for sample, fit in fitted_sources]
        if photo is not None:
            sources.append(photo_source(photo, chart, inputs.shared))
    except CalculationRefused as error:
        return combine_face(face, chart, [], [*warnings, str(error)], inputs.shared)
    return combine_face(face, chart, sources, warnings, inputs.shared)


def measure_survey(project, *, solution=ACTIVE_SOLUTION, cancelled=None, progress=None, catalogue=None, only=None,
                   point_inputs=None):
    """Load one project generation and estimate its faces or one requested face."""
    root = Path(project).resolve(strict=True)
    with project_reader(root):
        if solution and not isinstance(solution, SurveySolution):
            solution = resolve_survey_solution(root, solution)
        suffix = solution.suffix if solution else ACTIVE_SOLUTION
        if suffix is None:
            raise InvalidMeasurement(f"no saved adjustment for {solution.identity!r}")
        return _measure_saved_survey(root, suffix, cancelled, progress, catalogue, only, point_inputs)


def _measure_saved_survey(root, suffix, cancelled, progress, catalogue, only, point_inputs):
    with capture_reads() as records:
        objects = load_objects(root) if catalogue is None else catalogue
        scans = load_scans(root)
        if objects is None or scans is None:
            raise InvalidMeasurement("Measure needs saved objects and scans")
        settings = load_settings(root)
        snapshot = read_project_pose_snapshot(root, suffix, scans=scans)
        reference = identify_adjustment(root, suffix, snapshot.registration)
        clouds = AcquisitionScans.capture_placed_files(root, scans, snapshot.pose.transforms)
        audit = FaceInputAudit()
        pairs = measured_faces(root, reference.identity, objects, only=only, snapshot=snapshot, audit=audit)
        fit_files = clouds.for_fit(pairs, uses_find=audit.uses_find_evidence)
        if point_inputs is not None:
            point_inputs.require_current(root, required=(source.scan for source in fit_files.sources))
        owners = {face.id: None if obj is None else (obj.id, obj.name, face.direction) for obj, face in pairs}
        adjusted_photos = None
        if (snapshot.registration.get("reference") or {}).get("kind") == "photogrammetry":
            adjusted_photos = resolve_adjusted_photogrammetry(root, snapshot)
        photo, shared = survey_photo_inputs(snapshot, adjusted_photos, [face for _, face in pairs],
                                            settings.registration, load_matches(root), load_markers(root))
        values = _SurveyInputs(root, snapshot.pose, clouds.cloud_paths, photo, shared, records, measure_compute_backend())
        samples = []
        estimate = []
        if progress is not None:
            progress(0, len(pairs))
        for index, (owner, face) in enumerate(pairs, 1):
            if cancelled is not None and cancelled():
                return None
            if face.id in audit.unavailable:
                estimate.append(combine_face(face, None, [], [audit.unavailable[face.id]], shared))
            else:
                warning = audit.acquisition_warnings.get(face.id)
                initial_warnings = (warning,) if warning else ()
                estimate.append(_face_measurement(face, values, samples, owner, initial_warnings))
            if progress is not None:
                progress(index, len(pairs))
    frame = (snapshot.registration.get("reference") or {}).get("kind", "unknown")
    warnings = () if frame == "photogrammetry" else ("laser only — for diagnosis",)
    acquisition_notices = tuple(f"{face.name}: {audit.acquisition_warnings[face.id]}" for _, face in pairs
                                if face.id in audit.acquisition_warnings)
    return SurveyMeasurement(reference, frame, tuple(estimate), owners, shared, SurveyReadSet(root, records, cloud_files=fit_files),
                             tuple(samples), warnings,
                             photogrammetry_frame_version(root, snapshot.registration, records), acquisition_notices)
