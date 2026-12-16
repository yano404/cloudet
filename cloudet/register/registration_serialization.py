"""Registration serialization.

Load publication and photogrammetry diagnostics only for the solution record that uses them.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from cloudet.core.covariance_numerics import symmetric_covariance
from cloudet.data.calculation_values import FITTED_PHOTO_INPUT_VERSION
from cloudet.data.files import publish_generation, remove_file
from cloudet.data.overlap_exclusions import exclusions_doc
from cloudet.data.pose_files import pose_snapshot_from_arrays
from cloudet.data.record_validation import require_shared_device_poses
from cloudet.data.registration_files import (
    ACTIVE_SOLUTION,
    covariance_path,
    perfect_photogrammetry_path,
    read_registration_file,
    registration_origin_values,
    transforms_path,
)
from cloudet.data.rules import RuleValues
from cloudet.register.adjustment_inputs import PHOTO_REFERENCE, observation_kinds
from cloudet.register.photo_share import perfect_photogrammetry_covariance
from cloudet.data.records import PreparedRecord, require_current_record
from cloudet.data.formats import TRANSFORMS, encode_payload
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.register.adjustment_diagnostics import Adjustment
    from cloudet.register.adjustment_diagnostics import EdgeResidual, ObservationResidual, OutlierTest, PhotoResidual, PhotoResult
    from cloudet.register.results import RegistrationResult


def _rounded_vector(values, digits: int = 6) -> list[float]:
    return [round(float(value), digits) for value in np.asarray(values).ravel()]


def saved_test(test: OutlierTest | None, rules: RuleValues | None = None) -> dict | None:
    """Write a test and preserve its full probability when project rules are supplied."""
    if test is None:
        return None
    probability = float(f"{test.p:.4g}") if rules is None else float(test.p)
    return {"chi2": round(float(test.chi2), 4), "dof": int(test.dof), "p": probability,
            "level": (rules or RuleValues()).test_level(test.p)}


def _edge_record(edge: EdgeResidual) -> dict:
    return {"chi2": round(float(edge.chi2), 4), "dof": int(edge.dof), "test": saved_test(edge.test)}


def _photo_residual_record(point: PhotoResidual) -> dict:
    return {
        "name": point.name, "marker": point.marker, "residual_mm": _rounded_vector(point.residual_mm, 5),
        "residual_normal_mm": None if point.normal is None else round(point.residual_normal_mm, 5),
        "residual_tangent_mm": None if point.normal is None else round(point.residual_tangent_mm, 5),
        "normalized": round(point.normalized, 3),
        "sigma_mm": round(float(np.sqrt(np.trace(point.covariance) / 3)), 6), "test": saved_test(point.test),
    }


def _photogrammetry_record(photo: PhotoResult) -> dict:
    if not photo.covariance.size:
        return {"unused": list(photo.unused), "points": []}
    similarity = photo.similarity
    return {
        "similarity": {
            "rotation": [_rounded_vector(row, 12) for row in similarity.rotation],
            "translation": _rounded_vector(similarity.translation, 6), "scale": round(float(similarity.scale), 12),
        },
        "centroid": _rounded_vector(photo.centroid, 6),
        "std": {"rotation_urad": round(photo.rotation_std_rad * 1e6, 3),
                "translation_mm": round(photo.translation_std_mm, 6),
                "scale_ppm": None if photo.scale_std is None else round(photo.scale_std * 1e6, 3)},
        "unused": list(photo.unused),
        "points": [_photo_residual_record(point) for point in photo.residuals],
    }


def _observation_record(observation: ObservationResidual) -> dict:
    record = {
        "scan": observation.scan, "marker": observation.marker, "kind": observation.kind,
        "residual_mm": _rounded_vector(observation.residual_mm, 5),
        "sigma_mm": float(observation.sigma_mm), "normalized": round(observation.normalized, 3),
        "test": saved_test(observation.test),
    }
    if observation.reading_id:
        record["reading_id"] = observation.reading_id
    if observation.sigma_normal_mm is not None:
        record.update(normal=_rounded_vector(observation.normal, 6),
                      sigma_normal_mm=float(observation.sigma_normal_mm),
                      sigma_tangent_mm=float(observation.sigma_tangent_mm),
                      residual_normal_mm=round(float(observation.residual_normal_mm), 5),
                      residual_tangent_mm=round(float(observation.residual_tangent_mm), 5))
    return record


def registration_doc(res: RegistrationResult) -> dict:
    """The adjustment as ``transforms.json`` holds it (without its ``adjustment_id``, which a save gives): what a
    window shows of an adjustment not saved, and what :func:`save_registration` writes."""
    a = res.adjustment
    used = {(e.source, e.target): e for e in a.edges}
    doc = {
        "version": TRANSFORMS.version,
        "units": "mm",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": asdict(res.params),
        "origin": registration_origin_values(a.origin),
        "converged": bool(a.converged),
        "pose_converged": a.converged if a.pose_converged is None else a.pose_converged,
        "vce_status": a.vce_status,
        "iterations": int(a.iterations),
        **({"observation_versions": res.snapshot.observation_versions()} if res.snapshot is not None else {}),
        "sigma0_sq": None if a.sigma0_sq is None else float(a.sigma0_sq),
        "used_observations": observation_kinds(res.params),
        "excluded_scans": list(res.excluded),
        "excluded_edges": exclusions_doc(res.edge_exclusions),
        "reference": ({"kind": PHOTO_REFERENCE} if res.params.reference == PHOTO_REFERENCE else
                      {"kind": "scan", "scan": next((s for s, d in a.scans.items() if d.fixed), None)}),
        "transforms": {sid: [_rounded_vector(row, 9) for row in T] for sid, T in a.transforms.items()},
        "scans": {
            sid: {
                "fixed": bool(d.fixed),
                "hops": int(d.hops),
                "center": _rounded_vector(d.center, 3),
                "displacement_mm": _rounded_vector(d.displacement, 4),
                "rotation_urad": round(float(d.rotation_rad) * 1e6, 2),
                "translation_std_max_mm": round(float(d.translation_std_max_mm), 5),
                "translation_weak_direction": _rounded_vector(d.translation_weak_direction, 3),
                "rotation_std_max_urad": round(float(d.rotation_std_max_rad) * 1e6, 3),
            }
            for sid, d in a.scans.items()
        },
        "classes": {
            name: {field: (None if value is None else round(float(value), 6) if isinstance(value, float) else int(value))
                   for field, value in asdict(stats).items()}
            for name, stats in a.classes.items()
        },
        "edges": [
            {
                "source": p[0],
                "target": p[1],
                "used": ok,
                **({"reason": why} if why else {}),
                **(_edge_record(used[p]) if p in used else {}),
            }
            for p, (ok, why) in res.edge_status.items()
        ],
        "observations": [_observation_record(observation) for observation in a.observations],
        "markers": {marker: _rounded_vector(position, 5) for marker, position in a.markers.items()},
    }
    if a.photogrammetry is not None:
        doc["photogrammetry"] = _photogrammetry_record(a.photogrammetry)
        photo_version = res.snapshot.fitted_photo_version(a.photo_names) if res.snapshot is not None else None
        if photo_version is not None:
            doc[FITTED_PHOTO_INPUT_VERSION] = photo_version
    if res.params.cone_position_shifts:
        doc["cone_shifts"] = a.cone_shifts
    if a.device_positions:
        doc["device_positions"] = a.device_positions
    return doc


def save_registration(root: str | Path, res: RegistrationResult, *, name: str = ACTIVE_SOLUTION) -> Path:
    """Write ``transforms.json`` and ``covariance.npz`` (``name``: the
    ``_<name>`` pair kept for comparison; the registration in use is unchanged)."""
    return prepare_registration(root, res, name=name).publish()


def prepare_registration(root: str | Path, res: RegistrationResult, *, name: str = ACTIVE_SOLUTION) -> _RegistrationWrite:
    """Check a converged result before its files, history or previous adjustment are touched."""
    root = Path(root)
    a = res.adjustment
    doc = registration_doc(res)
    require_shared_device_poses(doc["transforms"], a.device_positions)
    doc["adjustment_id"] = uuid.uuid4().hex
    transforms = transforms_path(root, name)
    record = PreparedRecord(transforms, TRANSFORMS, encode_payload(TRANSFORMS, doc),
                            root=root, inputs=getattr(res, "inputs", ()))
    registration = read_registration_file(transforms, contents=record.contents)
    arrays = {
        "covariance": symmetric_covariance(a.covariance),
        "origin": a.origin,
        "scan_ids": np.array(list(a.scan_columns), dtype=str),
        "scan_columns": np.array(list(a.scan_columns.values()), dtype=np.int64),
        "marker_ids": np.array(list(a.marker_columns), dtype=str),
        "marker_columns": np.array(list(a.marker_columns.values()), dtype=np.int64),
        "adjustment_id": np.array(doc["adjustment_id"]),
        "photo_cross": a.photo_cross,
        "photo_names": np.array(list(a.photo_names), dtype=str),
        "photo_covariance": symmetric_covariance(a.photo_covariance),
    }
    if registration["converged"]:
        pose_snapshot_from_arrays(registration, arrays, covariance_path(root, name).name, name=name)
    return _RegistrationWrite(root, name, record, arrays, a)


@dataclass(frozen=True)
class _RegistrationWrite:
    root: Path
    name: str
    record: PreparedRecord
    arrays: dict[str, np.ndarray]
    adjustment: Adjustment

    def for_solution(self, name: str, operation_input: dict) -> _RegistrationWrite:
        """Include the operation receipt before publishing a named adjustment."""
        record = self.record.for_related_record(transforms_path(self.root, name), operation_input)
        return replace(self, name=name, record=record)

    def publish(self) -> Path:
        """Write the covariance files first and finish with the matching transforms record."""
        transforms = transforms_path(self.root, self.name)
        require_current_record(transforms, TRANSFORMS)
        covariance = covariance_path(self.root, self.name)
        tmp = covariance.with_name(covariance.name + ".tmp.npz")
        np.savez(tmp, **self.arrays)
        publish_generation(((tmp, covariance),))

        perfect_path = perfect_photogrammetry_path(self.root, self.name)
        perfect = perfect_photogrammetry_covariance(self.adjustment)
        if perfect is None:
            remove_file(perfect_path)
        else:
            tmp = perfect_path.with_name(perfect_path.name + ".tmp.npz")
            np.savez(tmp, covariance=symmetric_covariance(perfect), origin=self.arrays["origin"],
                     scan_ids=self.arrays["scan_ids"], scan_columns=self.arrays["scan_columns"],
                     adjustment_id=self.arrays["adjustment_id"])
            publish_generation(((tmp, perfect_path),))
        return self.record.publish()
