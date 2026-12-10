"""Translate one position's recorded observations into scene geometry."""

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.gui.common.scene_content import LabelledPoint

CONE_COLOUR = "#b45309"
PAIRED_STICKER = "#193b78"
UNPAIRED_STICKER = "#8c8c8c"
SELECTED_MARK_SIZE = 7  # Screen size in pixels of the selected sticker.


def position_members(scans, position_id):
    """Return the scans at a position, including the unassigned group."""
    return scans.members(position_id) if position_id else [scan for scan in scans if not scan.position_key]


def position_marks(membership, position_id, members, matrices, *, filename=None, cone=None, sticker=None):
    """Return the reference scan and transformed observations of a position."""
    representative = next((scan.id for scan in members if scan.id in matrices), None)
    cones = () if representative is None else _cones(
        membership.files, position_id, matrices[representative], filename, cone,
    )
    stickers = _stickers(membership.stickers.get(position_id, {}), membership.pairs, matrices, position_id, sticker)
    return representative, (*cones, *stickers)


def _cones(files, position_id, transform, filename, cone):
    for (owner, source), rows in files.items():
        if owner != position_id or (filename is not None and source != filename):
            continue
        for row, observation in enumerate(rows):
            if cone and cone != observation.marker:
                continue
            position = transform_point(transform, np.asarray(observation.xyz))
            yield LabelledPoint(("cone", position_id, source, row), position, CONE_COLOUR,
                                observation.marker, symbol="cross")


def _stickers(stickers, pairs, matrices, position_id, selected):
    for name, observations in stickers.items():
        if selected is not None and selected != name:
            continue
        pair = pairs.get(name)
        for row, observation in enumerate(observations):
            transform = matrices.get(observation.scan)
            if transform is None:
                continue
            position = transform_point(transform, np.asarray(observation.xyz))
            label = f"{name} · {pair.photo}" if pair else name
            yield LabelledPoint(
                ("sticker", position_id, name, row), position, PAIRED_STICKER if pair else UNPAIRED_STICKER,
                label, size=SELECTED_MARK_SIZE if selected else None, symbol="filled_circle" if pair else "circle",
            )
