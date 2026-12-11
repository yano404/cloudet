"""Expose the measured scan footprints as short-click targets."""

import numpy as np

from cloudet.gui.common.scene_content import LabelledPoint, PickTarget, Stroke

FACE_MARK_COLOUR = "#193b78"
FACE_OUTLINE_WIDTH = 2  # Screen pixels for the measured source footprint.
FACE_ANCHOR_SIZE = 5  # Screen pixels for records that have only a fitted centre.


def face_marks(record, shown_scans, to_display):
    """Return the face outlines, fallback centres and their matching click targets."""
    if record is None or not record.is_current:
        return (), (), ()
    outlines, centres, targets = [], [], []
    shown = set(shown_scans)
    for identity, face in record.body["faces"].items():
        sources = [source for source in face.get("sources", ()) if source.get("scan") is None or source["scan"] in shown]
        if not sources:
            continue
        polygons = [source["outline_xyz_mm"] for source in sources if "outline_xyz_mm" in source]
        if polygons:
            for index, polygon in enumerate(polygons):
                vertices = to_display(np.asarray(polygon))
                outlines.append(Stroke((identity, index), vertices, FACE_MARK_COLOUR, FACE_OUTLINE_WIDTH,
                                       front=True, closed=True))
                targets.append(PickTarget(identity, vertices, filled=True))
        elif (chart := face.get("chart")) is not None:
            point = to_display(np.asarray(face.get("anchor_xyz_mm", chart["origin_xyz_mm"])))
            centres.append(LabelledPoint(("face", identity), point, FACE_MARK_COLOUR, "",
                                         size=FACE_ANCHOR_SIZE, symbol="circle", front=True))
            targets.append(PickTarget(identity, point[None]))
    return tuple(outlines), tuple(centres), tuple(targets)
