"""Translate previously recorded project and adjustment settings."""

import re

from cloudet.data.formats import OBJECTS, PHOTOGRAMMETRY
from cloudet.data.object_storage import objects_path
from cloudet.data.photo_exclusions import photo_objects_from_document
from cloudet.data.photogrammetry import photogrammetry_from_payload, photogrammetry_path
from cloudet.data.record_validation import validate_settings_values
from cloudet.migrate.record_conversion import load_conversion_payload


_RENAMED = {
    "long_sigma_mm": ("icp_shared_sigma_mm", "face_gap_surface_sigma_mm", "face_sigma_mm"),
    "block_mm": ("icp_block_mm", "face_gap_block_mm"),
}
_HOLD = ("hold_sticker_normal", "hold_sticker_tangent")
_POINT_NAME = re.compile(r"^([A-Za-z]+\d*[A-Za-z]+?)\d+$")


def migrate_settings(root, document):
    """Preserve the values previously used when opening a settings document."""
    sections = dict(document)
    if "registration" in sections:
        registration = _registration_fields(root, sections["registration"])
        old_hold = registration.pop("hold_sticker_sigma", None)
        if old_hold is not None and not any(name in registration for name in _HOLD):
            validate_settings_values("registration", {"hold_sticker_sigma": old_hold}, {"hold_sticker_sigma": True})
            registration.update(dict.fromkeys(_HOLD, old_hold))
        sections["registration"] = registration
    if "detection" in sections:
        detection = dict(sections["detection"])
        for name in ("cylinder_shell_half_width_mm", "cylinder_axial_half_length_mm", "compute_backend"):
            detection.pop(name, None)
        if detection.get("ransac_backend") == "numpy":
            detection["ransac_backend"] = "seeded"
        sections["detection"] = detection
    if "rules" in sections:
        rules = dict(sections["rules"])
        rules.pop("inspect_split_sigma", None)
        if "same_plane_mm" in rules:
            rules.setdefault("pick_same_face_mm", rules["same_plane_mm"])
        sections["rules"] = rules
    return None if sections == document else sections


def migrate_adjustment_settings(root, document):
    """Preserve the options previously read from a saved adjustment."""
    previous = document.get("params")
    if not previous:
        return None
    params = _registration_fields(root, previous)
    # The former switch only applied to project settings, never to saved adjustments.
    params.pop("hold_sticker_sigma", None)
    return None if params == previous else {**document, "params": params}


def _registration_fields(root, values):
    current = dict(values)
    for previous, names in _RENAMED.items():
        if previous in current:
            value = current.pop(previous)
            for name in names:
                current.setdefault(name, value)
    if isinstance(raw := current.get("photogrammetry_exclude"), str):
        groups = tuple(dict.fromkeys(item.strip() for item in raw.split(",") if item.strip()))
        selected, unmapped = _photo_groups(root, groups)
        current["photogrammetry_exclude"] = list(selected)
        current["unmapped_photogrammetry_groups"] = list(unmapped)
    return current


def _photo_groups(root, groups):
    if not groups:
        return (), ()
    try:
        path = photogrammetry_path(root)
        photos = photogrammetry_from_payload(path, load_conversion_payload(path, PHOTOGRAMMETRY))
        objects = photo_objects_from_document(load_conversion_payload(objects_path(root), OBJECTS))
    except (OSError, ValueError, KeyError, TypeError):
        return (), groups
    names = {point.name for point in photos.points}
    former = {}
    for name in names:
        match = _POINT_NAME.match(name)
        group = match.group(1)[:-1] if match is not None else name
        former.setdefault(group, set()).add(name)
    kept = []
    unmapped = []
    for group in groups:
        points = former.get(group)
        matches = [obj.id for obj in objects if points and obj.points & names == points]
        if len(matches) == 1:
            kept.append(matches[0])
        else:
            unmapped.append(group)
    return tuple(dict.fromkeys(kept)), tuple(unmapped)
