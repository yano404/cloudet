"""Find the side of a plane on which its photogrammetry stickers stand."""

import numpy as np

from cloudet.core.se3 import rotate_vector
from cloudet.core.plane_levels import height_reference_plane
from cloudet.measure.constants import MIN_OBJECT_SIDE_MM


def sticker_outward(names, transforms, matches, markers) -> np.ndarray | None:
    """Determine the sticker offset direction from already-read matches and observations."""
    if matches is None or markers is None:
        return None
    marker_of = {p.photo: p.marker for p in matches.used_pairs()}
    want = {marker_of[n] for n in names if n in marker_of}
    acc = np.zeros(3)
    for o in markers.observations:
        if o.kind != "sticker" or o.marker not in want or o.scan not in transforms or not o.use:
            continue
        if o.face_xyz is not None and o.offset_mm:
            v = np.asarray(o.xyz, dtype=np.float64) - np.asarray(o.face_xyz, dtype=np.float64)
        elif o.normal is not None:
            v = np.asarray(o.normal, dtype=np.float64)
        else:
            continue
        if np.linalg.norm(v) == 0:
            continue
        acc += rotate_vector(transforms[o.scan], v / np.linalg.norm(v))
    k = float(np.linalg.norm(acc))
    return None if k == 0 else acc / k


def object_outward(names, owner_points, points) -> np.ndarray | None:
    """Orient the face away from the owner's distinct, usable photo points."""
    face_names = set(names)
    selected = sorted(face_names & points.keys())
    other = sorted((set(owner_points) - face_names) & points.keys())
    if len(selected) < 3 or not other:
        return None
    face = np.array([points[name] for name in selected], dtype=np.float64)
    normal, centre = height_reference_plane(face)
    object_centre = np.mean([points[name] for name in (*selected, *other)], axis=0)
    separation = float((centre - object_centre) @ normal)
    if abs(separation) < MIN_OBJECT_SIDE_MM:
        return None
    return normal if separation > 0 else -normal
