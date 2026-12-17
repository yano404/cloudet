"""Validate the recorded inputs of photogrammetry correspondence actions."""

from dataclasses import dataclass, fields
from sys import float_info

from cloudet.data.constants import PHOTO_MATCH_MM
from cloudet.data.files import is_sha256_digest
from cloudet.data.record_validation import require_photo_use_flags
from cloudet.data.records import InvalidRecord, is_nonblank_string


MATCH_COMPUTE = "register.match.compute"
MATCH_LINK = "register.match.link"
EXCLUDE_PHOTOGRAMMETRY = "register.photo.exclude"
MATCH_EDIT_NAMES = ("link", "exclude", "include", "unlink")
MATCH_EDITS = frozenset(f"register.match.{name}" for name in MATCH_EDIT_NAMES)
MATCH_ACTIONS = MATCH_EDITS | {MATCH_COMPUTE, EXCLUDE_PHOTOGRAMMETRY}


@dataclass(frozen=True)
class PhotoMatchOptions:
    """Choose the search, scale and distance limits for photogrammetry pairing."""

    tolerance_mm: float = PHOTO_MATCH_MM
    sigma_mm: float = 0.3
    fixed_scale: bool = False
    neighbours: int = 7
    max_hypotheses: int = 4000
    seed: int = 0
    near_mm: float | None = None


def _number(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _xyz(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_number, value))


def _named_points(rows):
    if not isinstance(rows, list) or any(
            not isinstance(row, list) or len(row) != 2 or not is_nonblank_string(row[0]) or not _xyz(row[1])
            for row in rows):
        return False
    return len(rows) == len({name for name, _ in rows})


def _settings(options):
    return (isinstance(options, dict) and options.keys() == {field.name for field in fields(PhotoMatchOptions)}
            and all(_number(options[key]) for key in ("tolerance_mm", "sigma_mm"))
            and type(options["fixed_scale"]) is bool
            and all(type(options[key]) is int for key in ("neighbours", "max_hypotheses", "seed"))
            and (options["near_mm"] is None or _number(options["near_mm"])))


def _photo_targets(operation):
    targets = operation.targets
    if any(not target.startswith("photo:") or not is_nonblank_string(target.removeprefix("photo:")) for target in targets):
        raise InvalidRecord(f"{operation.kind}: expected recorded photo point targets.")
    names = tuple(target.removeprefix("photo:") for target in targets)
    if not names or len(names) != len(set(names)):
        raise InvalidRecord(f"{operation.kind}: expected distinct recorded photo point targets.")
    return names


def _require_calculation(values):
    inputs, pairs = values.get("inputs"), values.get("pairs")
    if (not _settings(values.get("settings")) or not is_nonblank_string(values.get("at"))
            or not _named_points(values.get("stickers")) or not _named_points(values.get("photos"))
            or not isinstance(inputs, list) or any(not isinstance(entry, dict) for entry in inputs)
            or not isinstance(pairs, list) or any(not isinstance(pair, list) or len(pair) != 2
                                                   or not all(map(is_nonblank_string, pair)) for pair in pairs)):
        raise InvalidRecord("register.match.compute: invalid recorded matching inputs.")


def _require_manual_edit(operation):
    values = operation.values
    if len(_photo_targets(operation)) != 1:
        raise InvalidRecord(f"{operation.kind}: expected one recorded photo point target.")
    marker, coordinates, distance = (values.get(key) for key in ("marker", "photo_xyz", "distance_mm"))
    reason, reason_required = values.get("reason"), values.get("reason_required")
    if (not {"marker", "photo_xyz", "distance_mm"} <= values.keys()
            or (marker is not None and not is_nonblank_string(marker))
            or (coordinates is not None and not _xyz(coordinates))
            or (distance is not None and not _number(distance))
            or "reason" not in values or type(reason_required) is not bool
            or (not isinstance(reason, str) and not (reason is None and not reason_required))
            or not is_nonblank_string(values.get("at")) or not is_nonblank_string(values.get("day"))):
        raise InvalidRecord(f"{operation.kind}: invalid recorded matching edit.")
    if operation.kind == MATCH_LINK and (marker is None or coordinates is None or distance is None or distance < 0):
        raise InvalidRecord(f"{operation.kind}: a link requires a sticker, photo coordinates and a nonnegative distance.")


def _require_exclusion(operation):
    values = operation.values
    names = _photo_targets(operation)
    flags = values.get("use")
    try:
        require_photo_use_flags(flags)
    except ValueError as error:
        raise InvalidRecord(str(error)) from error
    if set(names) != flags.keys():
        raise InvalidRecord(f"{operation.kind}: the targets differ from the recorded photo use flags.")
    order = values.get("previous_order")
    if (not isinstance(order, list) or not all(map(is_nonblank_string, order)) or len(order) != len(set(order))
            or not is_sha256_digest(values.get("previous_photo_version")) or not is_nonblank_string(values.get("day"))):
        raise InvalidRecord(f"{operation.kind}: invalid recorded photo exclusion.")


def require_photo_registration_operation(operation):
    """Require the inputs of a current correspondence action, including its prior version."""
    kind, values = operation.kind, operation.values
    if kind not in MATCH_ACTIONS:
        return
    if {"matching", "pairs_after"} & values.keys():
        raise InvalidRecord(f"{kind}: earlier matching snapshots and pair notes are unsupported.")
    version = values.get("matching_version")
    if ("matching_version" not in values or (version is None and kind in MATCH_EDITS)
            or (version is not None and not is_sha256_digest(version))):
        raise InvalidRecord(f"{kind}: invalid or missing preceding matching version.")
    if kind == MATCH_COMPUTE:
        _require_calculation(values)
    elif kind == EXCLUDE_PHOTOGRAMMETRY:
        _require_exclusion(operation)
    else:
        _require_manual_edit(operation)


def require_photo_registration_operations(operations):
    """Check correspondence records even when an operation is suppressed."""
    for operation in operations:
        require_photo_registration_operation(operation)
