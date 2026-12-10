"""Translate one position's recorded observations into scene geometry."""

from dataclasses import replace

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.gui.common.scene_content import LabelledPoint

CONE_COLOUR = "#b45309"
PAIRED_STICKER = "#193b78"
UNPAIRED_STICKER = "#8c8c8c"
SELECTED_MARK_SIZE = 7  # Screen size in pixels of the selected sticker.
OMITTED_MARKERS = "Marker observations omitted"


def position_members(scans, position_id):
    """Return the scans at a position, including the unassigned group."""
    return scans.members(position_id) if position_id else [scan for scan in scans if not scan.position_key]


def position_marks(membership, position_id, members, matrices, *, filename=None, cone=None, sticker=None):
    """Return the reference scan, scene marks and count missing a saved pose."""
    representative = next((scan.id for scan in members if scan.id in matrices), None)
    cones = _cones(
        membership.files, position_id, representative, matrices, filename, cone,
    )
    stickers = _stickers(membership.stickers.get(position_id, {}), membership.pairs, matrices, position_id, sticker)
    observations = (*cones, *stickers)
    return representative, tuple(mark for mark in observations if mark is not None), observations.count(None)


def show_position_scene(window, content, omitted):
    """Display positioned marks and explain any missing pose in the status bar."""
    message = f"{OMITTED_MARKERS}: {omitted} without a saved pose." if omitted else None
    if message:
        window.status(message)
    elif window.status_message().startswith(OMITTED_MARKERS):
        window.status("")
    window.view3d.show_focus(replace(content, display_result=message))


def _cones(files, position_id, representative, matrices, filename, cone):
    for (file_position, source), rows in files.items():
        if file_position != position_id or (filename is not None and source != filename):
            continue
        for row, observation in enumerate(rows):
            if cone and cone != observation.marker:
                continue
            # The unassigned group shares a display colour but has no shared pose.
            coordinate_scan = representative if position_id else observation.scan
            transform = matrices.get(coordinate_scan)
            if transform is None:
                yield None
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
                yield None
                continue
            position = transform_point(transform, np.asarray(observation.xyz))
            label = f"{name} · {pair.photo}" if pair else name
            yield LabelledPoint(
                ("sticker", position_id, name, row), position, PAIRED_STICKER if pair else UNPAIRED_STICKER,
                label, size=SELECTED_MARK_SIZE if selected else None, symbol="filled_circle" if pair else "circle",
            )
