"""Translate one position's recorded observations into scene geometry."""

from collections import Counter
from dataclasses import replace

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.data.observation_ownership import ObservationExclusion, observation_owner
from cloudet.gui.common.scene_content import LabelledPoint, PHOTO_MARK_COLOUR

CONE_COLOUR = "#b45309"
UNPAIRED_STICKER = "#8c8c8c"
SELECTED_MARK_SIZE = 7  # Screen size in pixels of the selected sticker.
OMITTED_MARKERS = "Marker observations omitted"
NO_SAVED_POSE = "without a saved pose"


def position_members(scans, position_id):
    """Return the scans at a position, including the unassigned group."""
    return scans.members(position_id) if position_id else [scan for scan in scans if not scan.position_key]


def position_marks(membership, scans, position_id, members, matrices, *, filename=None, cone=None, sticker=None):
    """Return the reference scan, scene marks and reasons for each omitted observation."""
    representative = next((scan.id for scan in members if scan.id in matrices), None)
    cones = _cones(
        membership.files, scans, position_id, matrices, filename, cone,
    )
    stickers = _stickers(membership.stickers.get(position_id, {}), membership.pairs, matrices, position_id, sticker)
    observations = (*cones, *stickers)
    marks = tuple(mark for mark in observations if isinstance(mark, LabelledPoint))
    omitted = Counter(reason for reason in observations if isinstance(reason, str))
    return representative, marks, omitted


def show_position_scene(window, content, omitted, *, preserve_scene=False):
    """Display positioned marks and explain omissions in the status bar."""
    details = ", ".join(f"{count} {reason}" for reason, count in sorted(omitted.items()))
    message = f"{OMITTED_MARKERS}: {details}." if details else None
    if message:
        window.status(message, workspace="register")
    elif window.status_message(workspace="register").startswith(OMITTED_MARKERS):
        window.status("", workspace="register")
    window.placed_view.show_focus(replace(content, display_result=message), preserve_scene=preserve_scene)


def _cones(files, scans, position_id, matrices, filename, cone):
    representatives = scans.position_representatives()
    for (file_position, source), rows in files.items():
        if file_position != position_id or (filename is not None and source != filename):
            continue
        for row, observation in enumerate(rows):
            if cone and cone != observation.marker:
                continue
            owner = observation_owner(scans, observation, representatives=representatives)
            if owner.exclusion is ObservationExclusion.UNASSIGNED:
                yield owner.exclusion.value
                continue
            transform = owner.saved_pose(matrices, shared_position=True)
            if transform is None:
                yield NO_SAVED_POSE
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
                yield NO_SAVED_POSE
                continue
            position = transform_point(transform, np.asarray(observation.xyz))
            label = f"{name} · {pair.photo}" if pair else name
            yield LabelledPoint(
                ("sticker", position_id, name, row), position, PHOTO_MARK_COLOUR if pair else UNPAIRED_STICKER,
                label, size=SELECTED_MARK_SIZE if selected else None, symbol="filled_circle" if pair else "circle",
            )
