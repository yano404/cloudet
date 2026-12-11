"""Find the side of a plane on which its photogrammetry stickers stand."""

import re

import numpy as np

from cloudet.core.se3 import rotate_vector
from cloudet.register.plane_levels import height_reference_plane


STICKER_RE = re.compile(r"^(?P<head>[A-Za-z]+\d*[A-Za-z]+?)(?P<num>\d+)$")


def sticker_outward(names, transforms, matches, markers) -> np.ndarray | None:
    """Determine the sticker offset direction from already-read matches and observations."""
    if matches is None or markers is None:
        return None
    marker_of = {p.photo: p.marker for p in matches.used_pairs()}
    want = {marker_of[n] for n in names if n in marker_of}
    acc = np.zeros(3)
    for o in markers.observations:
        if o.marker not in want or o.scan not in transforms or not o.use:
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


def shape_outward(names, points: dict) -> np.ndarray | None:
    """Orient the sticker plane away from the centroid of the object's photogrammetry points.

    Infer the object group from each point name. A plane with no points from other
    faces, or a centroid within 5 mm of the plane, has no inferred outward side.
    """
    def object_group(point_name):
        match = STICKER_RE.match(str(point_name))
        return None if match is None else match.group("head")[:-1]

    names = [n for n in names if n in points]
    if len(names) < 3:
        return None
    groups = {object_group(name) for name in names}
    if len(groups) != 1 or None in groups:
        return None
    group = groups.pop()
    others = [np.asarray(points[name], dtype=np.float64)
              for name in points if object_group(name) == group and name not in set(names)]
    if not others:
        return None
    P = np.array([np.asarray(points[n], dtype=np.float64) for n in names])
    n, c = height_reference_plane(P)
    off = float((c - np.mean(others + list(P), axis=0)) @ n)
    if abs(off) < 5.0:
        return None
    return n if off > 0 else -n
