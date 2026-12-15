"""Suggest opposing measured faces for the centre and size commands."""

import math

import numpy as np

from cloudet.data.survey.centre_size_recipe import OppositeFaces
from cloudet.data.survey.dimension_recipe import OPPOSITE_SIDES, SIDE_NAMES


def named_sides(faces):
    """Suggest only side assignments whose direction identifies one face."""
    matches = {}
    for face in faces:
        direction = (face.direction or "").strip().upper()
        side = SIDE_NAMES.get(direction, direction)
        matches.setdefault(side, []).append(face.id)
    return {side: ids[0] for side, ids in matches.items() if len(ids) == 1}


def _opposing_candidates(record, faces, choices):
    """Pair unambiguously named sides, then match unlabelled aligned planes."""
    named = named_sides(faces)
    chosen = set(named.values())
    for choice in choices:
        if choice.face_id in chosen:
            continue
        fit = record.face(choice.face_id)
        anchor = np.asarray(record.body["faces"][choice.face_id].get("anchor_xyz_mm", fit.chart.origin))
        axis = int(np.argmax(np.abs(fit.plane.normal)))
        signed_axis = fit.plane.normal[axis]
        column = anchor[axis]
        if abs(signed_axis) >= MIN_AXIS_ALIGNMENT:
            yield axis, column, choice


MIN_AXIS_ALIGNMENT = math.cos(math.radians(15))  # Skip planes far from an orthogonal width axis.


def opposite_face_pairs(record, faces, choices):
    """Choose low and high fitted planes for the three widths of an object."""
    identities = {face.id for face in faces}
    choices = tuple(choice for choice in choices if choice.face_id in identities)
    available = {choice.face_id: choice for choice in choices}
    names = named_sides(faces)
    candidates = tuple(_opposing_candidates(record, faces, choices))
    pairs = []
    for index, (axis, negative, positive) in enumerate(OPPOSITE_SIDES):
        lower, upper = available.get(names.get(negative)), available.get(names.get(positive))
        ordered = sorted((entry for entry in candidates if entry[0] == index), key=lambda entry: entry[1])
        if len(ordered) >= 2 and lower is None and upper is None:
            lower, upper = ordered[0][2], ordered[-1][2]
        pairs.append(OppositeFaces(axis, lower, upper))
    return tuple(pairs)
