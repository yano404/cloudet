"""Read the project inputs of one Measure run and resolve the assigned face sources."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.core.pose_uncertainty import PoseCovariance, PoseStatus, twist_jacobian_point
from cloudet.core.se3 import skew, transform_rows
from cloudet.data.files import capture_reads, content_digest, project_reader
from cloudet.data.group_files import read_group
from cloudet.data.group_storage import load_group_indices
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.markers import load_markers
from cloudet.data.objects import load_objects
from cloudet.data.photogrammetry import load_matches, load_photogrammetry
from cloudet.data.pose_files import PoseSnapshot, read_pose_snapshot
from cloudet.data.records import record_inputs
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.data.store import load_settings
from cloudet.measure.face_block_fit import FaceChart, MIN_RELIABLE_BLOCKS, fit_block_plane
from cloudet.measure.face_covariance import FaceSourceEstimate, SharedFaceErrors, combine_face
from cloudet.measure.fitted_face_inputs import scan_groups_dir
from cloudet.measure.measure_photo import fit_photo_plane, photo_source, survey_photo_inputs
from cloudet.measure.survey_solution import SurveySolution, adjustment_suffix, identify_adjustment
from cloudet.register.results import require_converged_solution


@dataclass(frozen=True)
class SurveyMeasurement:
    """Measured geometry and its provenance, in the coordinate frame of one solution."""

    solution: SurveySolution
    frame: str
    faces: tuple
    owners: dict
    shared: SharedFaceErrors
    inputs: InputSnapshot
    point_samples: tuple
    warnings: tuple[str, ...]

    @property
    def solution_id(self) -> str:
        """The identity used to address the saved measurement."""
        return self.solution.identity

    def provenance(self):
        return record_inputs(self.inputs.root, self.inputs.records)


@dataclass(frozen=True)
class _SurveyInputs:
    root: Path
    pose: PoseCovariance
    clouds: dict
    photo: object
    shared: SharedFaceErrors
    records: dict


def _survey_pose(root, scans, name):
    if not name and not transforms_path(root).exists() and len(scans.enabled()) == 1:
        scan = scans.enabled()[0].id
        fixed = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {scan: np.eye(4)}, frozenset({scan}))
        return PoseSnapshot({"adjustment_id": "scan-" + scan, "reference": {"kind": "scan"}}, fixed)
    snapshot = read_pose_snapshot(root, name)
    registration = snapshot.registration
    require_converged_solution(registration)
    if "converged" in registration and registration["converged"] is not True:
        raise ValueError("invalid convergence state in the selected solution")
    return snapshot


def _mark_points(inputs, source):
    folder = scan_groups_dir(inputs.root, source.scan, "register")
    group = read_group(folder, source.group_id)
    digest = content_digest(inputs.records[group.source.resolve()])
    if source.fingerprint and source.fingerprint != digest:
        raise ValueError("Mark face changed after assignment. Check the assignment in Mark.")
    inliers_path = group.inliers.get(("planes", source.plane_index))
    if group.ply is None or group.indices is None or inliers_path is None:
        raise ValueError("Mark face has no saved inlier points")
    inliers = np.load(inliers_path, allow_pickle=False)
    indices = load_group_indices(folder.parent, source.group_id, files=group)
    rows = np.flatnonzero(np.isin(indices, inliers))
    if len(rows) != len(np.unique(inliers)):
        raise ValueError("Mark face inliers do not match the group point indices")
    return read_ply_xyz_rows(group.ply, rows)


def _scan_plane(inputs, source, label):
    if source.kind == "pick" and source.region is None:
        raise ValueError("Pick has no vertex indices. Pick the face again.")
    pose = inputs.pose
    transform = pose.transforms.get(source.scan)
    if transform is None or pose.status(source.scan) is PoseStatus.ABSENT:
        raise ValueError("scan has no usable solved pose and covariance. Adjust again.")
    if source.kind == "mark":
        local = _mark_points(inputs, source)
    else:
        local = read_ply_xyz_rows(inputs.clouds[source.scan], source.region)
    # The points themselves belong to immutable scan inputs. Record the numerical
    # rows actually used without reopening and hashing the source PLY.
    fingerprint = content_digest(memoryview(np.ascontiguousarray(local, dtype="<f8")).cast("B"))
    return fit_block_plane(transform_rows(transform, local)), {"source": label, "sha256_points": fingerprint}


def _scan_source(label, scan, fitted, chart, inputs):
    local = fitted.chart
    pose = inputs.pose
    value, by_center, by_normal = chart.projection(local.origin, local.normal)
    fit_map = np.column_stack((by_center @ local.normal, -by_normal @ local.axes))
    fit = None if fitted.covariance is None else fit_map @ fitted.covariance @ fit_map.T
    jacobian = np.zeros((3, inputs.shared.size))
    column = inputs.shared.scan_columns.get(scan)
    if column is not None:
        jacobian[:, column:column + 6] = (by_center @ twist_jacobian_point(local.origin, pose.origin) +
                                         by_normal @ np.column_stack((-skew(local.normal), np.zeros((3, 3)))))
    return FaceSourceEstimate(label, scan, value, jacobian, fit, np.zeros((3, 3)), fitted.blocks)


def _face_measurement(face, inputs, point_samples):
    warnings, fitted_sources = [], []
    for source in face.sources:
        label = source.label()
        try:
            fitted, record = _scan_plane(inputs, source, label)
        except (OSError, IndexError, KeyError, ValueError, np.linalg.LinAlgError) as error:
            warnings.append(f"{label}: {error}")
            continue
        point_samples.append({"face": face.id, **record})
        fitted_sources.append((label, source.scan, fitted))
        if fitted.blocks < MIN_RELIABLE_BLOCKS:
            warnings.append(f"{label}: few blocks ({fitted.blocks})")
        if fitted.covariance is None:
            warnings.append(f"{label}: fit uncertainty unavailable")

    photo = None
    if face.photo and face.sources and not fitted_sources:
        warnings.append("No assigned scan source is usable. Review the assignments before measuring.")
    elif face.photo and inputs.photo is not None:
        try:
            photo = fit_photo_plane(face, inputs.photo, inputs.pose.transforms)
        except (ValueError, np.linalg.LinAlgError) as error:
            warnings.append(f"photogrammetry: {error}")
    elif face.photo:
        warnings.append("Photogrammetry is unavailable in this solution's frame.")

    centers = [fit.chart.origin for _, _, fit in fitted_sources]
    if photo is not None:
        centers.append(photo.center)
    if not centers:
        return combine_face(face, None, [], warnings or ["No assigned face source."], inputs.shared)
    normal = fitted_sources[0][2].chart.normal if fitted_sources else photo.normal
    chart = FaceChart.at(np.mean(centers, axis=0), normal)
    try:
        sources = [_scan_source(label, scan, fit, chart, inputs) for label, scan, fit in fitted_sources]
        if photo is not None:
            sources.append(photo_source(photo, chart, inputs.shared))
    except ValueError as error:
        return combine_face(face, chart, [], [*warnings, str(error)], inputs.shared)
    return combine_face(face, chart, sources, warnings, inputs.shared)


def measure_survey(project, *, solution=""):
    """Load one project generation and estimate every face, with its input versions."""
    root = Path(project).resolve(strict=True)
    with project_reader(root), capture_reads() as records:
        objects = load_objects(root)
        scans = load_scans(root)
        if objects is None or scans is None:
            raise ValueError("Measure needs saved objects and scans")
        settings = load_settings(root)
        suffix = adjustment_suffix(root, solution)
        snapshot = _survey_pose(root, scans, suffix)
        reference = identify_adjustment(root, suffix, snapshot.registration, records)
        clouds = {scan.id: resolve_cloud_path(root, scan) for scan in scans.enabled()}
        pairs = objects.faces()
        owners = {face.id: None if obj is None else (obj.id, obj.name, face.direction) for obj, face in pairs}
        photo, shared = survey_photo_inputs(snapshot, load_photogrammetry(root), [face for _, face in pairs],
                                            settings.registration, load_matches(root), load_markers(root))
        values = _SurveyInputs(root, snapshot.pose, clouds, photo, shared, records)
        samples = []
        estimate = tuple(_face_measurement(face, values, samples) for _, face in pairs)
    frame = (snapshot.registration.get("reference") or {}).get("kind", "unknown")
    warnings = () if frame == "photogrammetry" else ("laser only — for diagnosis",)
    return SurveyMeasurement(reference, frame, estimate, owners, shared, InputSnapshot(root, records),
                             tuple(samples), warnings)
