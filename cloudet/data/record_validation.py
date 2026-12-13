"""Validate the values a saved project record supplies to a calculation."""

from __future__ import annotations

from dataclasses import MISSING
import math

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused


# Allow for rounding when a rigid transform is serialized.
_RIGID_TOLERANCE = 1e-7


def _finite(value, where: str, *, undefined_test=None) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value) and undefined_test is not None and undefined_test(where):
            return
        raise CalculationRefused(f"{where}: expected a finite value")
    if isinstance(value, dict):
        for key, item in value.items():
            _finite(item, f"{where}.{key}", undefined_test=undefined_test)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite(item, where, undefined_test=undefined_test)


def _undefined_registration_test(where: str) -> bool:
    # A variance estimate has no value when the adjustment has no redundancy.
    return (where == "cloudet.transforms.sigma0_sq"
            or (where.startswith("cloudet.transforms.classes.") and where.endswith(".variance_factor")))


def _boolean_fields(row: dict, names: tuple[str, ...], where: str) -> None:
    for name in names:
        if name in row and type(row[name]) is not bool:
            raise CalculationRefused(f"{where}.{name}: expected true or false")


def _numeric_array(value, shape, where: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
        if shape == (3,):
            raise CalculationRefused(f"{where}: expected 3 values that are finite numbers")
        raise CalculationRefused(f"{where}: expected finite numbers with shape {shape}")
    return array


def _point_fields(row: dict, where: str) -> None:
    for field in ("xyz", "face_xyz", "xyz_detect", "normal"):
        if row.get(field) is not None:
            _numeric_array(row[field], (3,), f"{where}.{field}")
    if row.get("covariance") is not None:
        _numeric_array(row["covariance"], (3, 3), f"{where}.covariance")


def _rows(value, where: str):
    if not isinstance(value, (list, tuple)):
        raise CalculationRefused(f"{where!r} must be a list")
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise CalculationRefused(f"{where}[{index}] must be an object")
        yield row, f"{where}[{index}]"


def _scan_catalog(document):
    positions = set()
    for position, where in _rows(document.get("positions", []), "positions"):
        key = position.get("id")
        if not isinstance(key, str) or not key or key in positions:
            raise CalculationRefused(f"{where}: missing or repeated position ID")
        positions.add(key)
    scans = set()
    for scan, where in _rows(document.get("scans", []), "scans"):
        key = scan.get("id")
        if not isinstance(key, str) or not key or key in scans:
            raise CalculationRefused(f"{where}: missing or repeated scan ID")
        scans.add(key)
        _boolean_fields(scan, ("enabled", "fixed"), where)
        position = scan.get("position_id", "")
        if not isinstance(position, str) or (position and position not in positions):
            raise CalculationRefused(f"{where}.position_id: unknown position {position!r}")
        if not isinstance(scan.get("cloud"), str):
            raise CalculationRefused(f"{where}.cloud: expected a path")
        count = scan.get("n_points")
        if count is not None and (type(count) is not int or count < 0):
            raise CalculationRefused(f"{where}.n_points: expected a nonnegative integer")


def _transforms(document):
    _boolean_fields(document, ("converged", "pose_converged"), "adjustment")
    if "origin" in document:
        _numeric_array(document["origin"], (3,), "origin")
    scans = document.get("scans", {})
    if not isinstance(scans, dict):
        raise CalculationRefused("scans: expected an object")
    for scan, details in scans.items():
        if not isinstance(details, dict):
            raise CalculationRefused(f"scans.{scan}: expected an object")
        _boolean_fields(details, ("fixed",), f"scans.{scan}")
    matrices = document.get("transforms", {})
    if not isinstance(matrices, dict):
        raise CalculationRefused("transforms: expected an object")
    for scan, value in matrices.items():
        matrix = _numeric_array(value, (4, 4), f"transforms.{scan}")
        rotation = matrix[:3, :3]
        if not (np.allclose(matrix[3], (0, 0, 0, 1), atol=_RIGID_TOLERANCE)
                and np.allclose(rotation.T @ rotation, np.eye(3), atol=_RIGID_TOLERANCE)
                and np.isclose(np.linalg.det(rotation), 1.0, atol=_RIGID_TOLERANCE)):
            raise CalculationRefused(f"transforms.{scan}: expected a proper rigid transform")


def validate_record_payload(kind: str, document: dict) -> None:
    """Check a record after its fields have been decoded to their domain names."""
    if kind == "cloudet.transforms":
        _finite(document, kind, undefined_test=_undefined_registration_test)
        _transforms(document)
        return
    _finite(document, kind)
    if kind == "cloudet.scans":
        _scan_catalog(document)
    elif kind in ("cloudet.markers", "cloudet.photogrammetry"):
        key = "observations" if kind == "cloudet.markers" else "points"
        for row, where in _rows(document.get(key, []), key):
            _boolean_fields(row, ("use",), where)
            _point_fields(row, where)
            if kind == "cloudet.markers":
                for identity in ("plane_id", "circle_index"):
                    value = row.get(identity)
                    if value is not None and (type(value) is not int or value < 0):
                        raise CalculationRefused(f"{where}.{identity}: expected a nonnegative integer")
    elif kind == "cloudet.reference_points":
        for point, where in _rows(document.get("points", []), "points"):
            for row, location in _rows(point.get("observations", []), f"{where}.observations"):
                _boolean_fields(row, ("use",), location)
                _point_fields(row, location)
            world = point.get("world")
            if isinstance(world, dict):
                _point_fields(world, f"{where}.world")
    elif kind == "cloudet.overlap_index":
        centers = document.get("centers", {})
        if not isinstance(centers, dict):
            raise CalculationRefused("centers: expected an object")
        for scan, center in centers.items():
            _numeric_array(center, (3,), f"centers.{scan}")
    elif kind == "cloudet.photogrammetry_matches":
        _boolean_fields(document, ("fixed_scale",), kind)
        for row, where in _rows(document.get("pairs", []), "pairs"):
            _boolean_fields(row, ("fixed", "excluded"), where)


_POSITIVE_REGISTRATION_SETTINGS = frozenset({
    "icp_block_mm", "overlap_mm", "face_gap_block_mm", "max_iterations",
    "sticker_sigma_normal_mm", "sticker_sigma_tangent_mm", "photogrammetry_sigma_mm",
})
_NONNEGATIVE_REGISTRATION_SETTINGS = frozenset({
    "min_overlap_points", "min_blocks", "min_inliers", "voxel_mm", "icp_shared_sigma_mm",
    "face_gap_surface_sigma_mm", "face_sigma_mm", "photogrammetry_match_mm",
})


def validate_settings_values(section: str, values: dict, defaults: dict) -> None:
    """Compare each set value with the type of its setting."""
    for key, value in values.items():
        default = defaults.get(key)
        if default is None or default is MISSING:
            continue
        expected = type(default)
        accepted = (int, float) if expected is float else (list, tuple) if expected is tuple else (expected,)
        location = f"settings.{section}.{key}"
        if type(value) not in accepted:
            raise CalculationRefused(f"{location}: expected {expected.__name__}")
        _finite(value, location)
        if section == "registration":
            if key in _POSITIVE_REGISTRATION_SETTINGS and value <= 0:
                raise CalculationRefused(f"{location}: must be positive")
            if key in _NONNEGATIVE_REGISTRATION_SETTINGS and value < 0:
                raise CalculationRefused(f"{location}: must be nonnegative")


def validate_position_links(root, observations, *, scans=None) -> None:
    """Ensure that position IDs on observations exist in the project's catalog."""
    from cloudet.data.scans import legacy_position_id, load_scans

    observations = tuple(observations)
    requested = {observation.position_id for observation in observations if observation.position_id}
    if not requested:
        return
    scans = load_scans(root) if scans is None else scans
    known = {position.id for position in scans.positions} if scans is not None else set()
    legacy_names = {observation.position for observation in observations if observation.position}
    if scans is not None:
        legacy_names.update(scan.position for scan in scans if scan.position)
    known.update(legacy_position_id(name) for name in legacy_names)
    if requested - known:
        known.update(legacy_position_id(name) for name in _other_legacy_position_names(root))
    if unknown := requested - known:
        raise CalculationRefused(f"observations name unknown positions: {', '.join(sorted(unknown))}")


def _other_legacy_position_names(root):
    # Load payloads directly to avoid re-entering observation link validation.
    from cloudet.data.formats import MARKERS, REFERENCES, load_payload
    from cloudet.data.markers import markers_path
    from cloudet.data.references import references_path

    markers = markers_path(root)
    references = references_path(root)
    if markers.is_file():
        for row in load_payload(markers, MARKERS).get("observations", []):
            if row.get("position"):
                yield row["position"]
    if references.is_file():
        document = load_payload(references, REFERENCES)
        for point in document.get("points", []):
            for row in point.get("observations", []):
                if row.get("position"):
                    yield row["position"]
        # An older import could save derived IDs before persisting the scan catalog.
        for edit in document.get("edits", []):
            for field in ("before", "after"):
                row = edit.get(field)
                if isinstance(row, dict) and isinstance(row.get("position"), str) and row["position"]:
                    yield row["position"]
