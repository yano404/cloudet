"""Validate the values a saved project record supplies to a calculation."""

from __future__ import annotations

from dataclasses import MISSING
import math

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.records import UnsupportedRecord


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
        require_position_entry(position, where)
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
        require_position_link(scan, where)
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
        if not (np.allclose(matrix[3], (0, 0, 0, 1), rtol=0.0, atol=_RIGID_TOLERANCE)
                and np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=_RIGID_TOLERANCE)
                and np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=_RIGID_TOLERANCE)):
            raise CalculationRefused(f"transforms.{scan}: expected a proper rigid transform")
    require_shared_device_poses(matrices, document.get("device_positions", {}))


def require_shared_device_poses(matrices, positions) -> None:
    """Require one recorded pose for scans assigned to the same device position."""
    if not isinstance(positions, dict):
        raise CalculationRefused("device_positions: expected an object")
    poses_by_position = {}
    for scan, position in positions.items():
        if scan not in matrices:
            continue
        if not isinstance(position, str) or not position:
            raise CalculationRefused("device_positions: expected a position ID for each linked scan")
        matrix = matrices[scan]
        if not np.array_equal(poses_by_position.setdefault(position, matrix), matrix):
            raise CalculationRefused("transforms: different poses at the same device position")


def require_current_setting_fields(document):
    """Refuse obsolete project fields without interpreting their previous values."""
    require_current_registration_fields(document.get("registration", {}))
    detection = document.get("detection", {})
    retired = {"cylinder_shell_half_width_mm", "cylinder_axial_half_length_mm", "compute_backend"}
    if retired.intersection(detection) or detection.get("ransac_backend") == "numpy":
        raise UnsupportedRecord("Detection from an unsupported settings format.")
    rules = document.get("rules", {})
    if "inspect_split_sigma" in rules or ("same_plane_mm" in rules and "pick_same_face_mm" not in rules):
        raise UnsupportedRecord("Rules from an unsupported settings format.")


def require_current_registration_fields(options):
    """Refuse obsolete registration options in settings and saved adjustments."""
    retired = {"long_sigma_mm", "block_mm", "hold_sticker_sigma", "unmapped_photogrammetry_groups"}
    if retired.intersection(options) or isinstance(options.get("photogrammetry_exclude"), str):
        raise UnsupportedRecord("Registration options from an unsupported settings format.")


def require_current_matching_fields(document):
    """Refuse the pair version field used only by converted matchings."""
    if "original_pair_version" in document:
        raise UnsupportedRecord("The saved matching contains an unsupported original pair version.")


def require_photo_record_fields(path, document, *, stored: bool):
    """Validate photo field names before renaming the values."""
    for point, where in _rows(document.get("points", []), "points"):
        for previous, current in (("xyz", "xyz_mm"), ("covariance", "covariance_mm2")):
            if previous in point and current in point:
                raise UnsupportedRecord(f"{path}: {where} contains both {previous!r} and {current!r}")
            if stored and previous in point:
                raise UnsupportedRecord(f"{path}: {where} uses {previous!r}; expected {current!r}")
        if stored and "xyz_mm" not in point:
            raise UnsupportedRecord(f"{path}: {where} is missing 'xyz_mm'")


def _require_number(value, where):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise CalculationRefused(f"{where}: expected a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise CalculationRefused(f"{where}: non-finite number")


def _require_number_elements(value, where):
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim > 0):
        for index, item in enumerate(value):
            _require_number_elements(item, f"{where}[{index}]")
    else:
        _require_number(value, where)


def _require_observation_types(row, where, *, identities=(), numbers=()):
    _boolean_fields(row, ("use",), where)
    for name in identities:
        if name in row and not isinstance(row[name], str):
            raise CalculationRefused(f"{where}.{name}: expected a string")
    for name in numbers:
        if row.get(name) is not None:
            _require_number(row[name], f"{where}.{name}")
    for name in ("xyz", "face_xyz", "xyz_detect", "normal", "covariance"):
        if row.get(name) is not None:
            _require_number_elements(row[name], f"{where}.{name}")


def require_observation_sigma(value, where):
    """Check an optional default uncertainty before it is converted to a float."""
    if value is not None:
        _require_number(value, where)


def require_marker_reading_types(row, where):
    """Check one marker reading before converting its coordinates and uncertainties."""
    require_position_link(row, where)
    identities = ("scan", "marker", "class", "reading_id", "position_id", "source")
    numbers = ("sigma_mm", "offset_mm", "fit_sigma_mm", "offset_n", "offset_sigma_mm", "sigma_n_mm", "sigma_t_mm")
    _require_observation_types(row, where, identities=identities, numbers=numbers)


def require_saved_marker_sigmas(row, where):
    """Require sticker records to take their directional uncertainty from settings."""
    if row.get("class") == "sticker" and ("sigma_n_mm" in row or "sigma_t_mm" in row):
        raise CalculationRefused(f"{where}: sticker sigma_n_mm and sigma_t_mm are set in registration settings.")


def require_photo_point_types(row, where):
    """Check one measured photo point before converting its values."""
    _require_observation_types(row, where, identities=("name",), numbers=("sigma_mm",))


def require_marker_value_types(document):
    """Check the original values of current marker records before decoding observations."""
    if not isinstance(document, dict):
        raise CalculationRefused("markers: expected an object")
    require_observation_sigma(document.get("sigma_mm"), "markers.sigma_mm")
    for key in ("observations", "retired_stickers"):
        for row, where in _rows(document.get(key, []), key):
            require_marker_reading_types(row, where)


def require_photo_value_types(document):
    """Check current photo identities, coordinates and uncertainties in their original types."""
    if not isinstance(document, dict):
        raise CalculationRefused("photogrammetry: expected an object")
    require_observation_sigma(document.get("sigma_mm"), "photogrammetry.sigma_mm")
    for row, where in _rows(document.get("points", []), "points"):
        require_photo_point_types(row, where)


def require_photo_use_flags(flags):
    """Check every recorded photo exclusion flag before changing points or pairs."""
    if not isinstance(flags, dict):
        raise CalculationRefused("use: expected an object of point names and true or false values")
    _boolean_fields(flags, tuple(flags), "use")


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
                require_saved_marker_sigmas(row, where)
                require_position_link(row, where)
                for identity in ("plane_id", "circle_index"):
                    value = row.get(identity)
                    if value is not None and (type(value) is not int or value < 0):
                        raise CalculationRefused(f"{where}.{identity}: expected a nonnegative integer")
        if kind == "cloudet.markers":
            for row, where in _rows(document.get("retired_stickers", []), "retired_stickers"):
                require_saved_marker_sigmas(row, where)
                require_position_link(row, where)
    elif kind == "cloudet.reference_points":
        for point, where in _rows(document.get("points", []), "points"):
            for row, location in _rows(point.get("observations", []), f"{where}.observations"):
                _boolean_fields(row, ("use",), location)
                _point_fields(row, location)
                require_position_link(row, location)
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
        require_current_matching_fields(document)
        _boolean_fields(document, ("fixed_scale",), kind)
        for row, where in _rows(document.get("pairs", []), "pairs"):
            _boolean_fields(row, ("fixed", "excluded"), where)


def require_position_link(row, where):
    """Refuse a position name in place of a stable position ID."""
    if "position" in row:
        raise UnsupportedRecord(f"{where}: positions still use names. The current format requires position IDs.")


def require_position_entry(row, where):
    """Refuse the retired device-position alias field."""
    if "legacy_name" in row:
        raise UnsupportedRecord(f"{where}: positions contain an unsupported legacy_name field.")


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
