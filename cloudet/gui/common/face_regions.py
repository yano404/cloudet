"""Render the same surface and selection outlines in placed scenes."""

import numpy as np
from pyvista import PolyData

from cloudet.gui.common.scene_content import MeshMark, PickTarget, Stroke


UNASSIGNED_COLOUR = "#555c68"  # Neutral face colour when it has no owner.
MARK_GUIDE_COLOUR = "#535a65"  # A plane available for an explicit assignment.
FACE_OUTLINE_WIDTH = 2  # Source extents in screen pixels.
SELECTED_OUTLINE_WIDTH = 4  # Make the selected face distinct from nearby faces.
FACE_FILL_OPACITY = 0.32  # Keep the scan surface visible below the assigned region.


def face_regions(identity, target, title, polygons, colour, selected, to_display, *,
                 fitted, open_actions=False, region_selectable=False):
    """Build displayed polygons and their click targets using the same outline."""
    strokes, meshes, targets = [], [], []
    width = SELECTED_OUTLINE_WIDTH if selected else FACE_OUTLINE_WIDTH
    for index, polygon in enumerate(polygons):
        vertices = to_display(np.asarray(polygon))
        if len(vertices) < 2:
            continue
        key = (identity, index)
        closed = len(vertices) > 2
        strokes.append(Stroke(key, vertices, colour, width, front=True, closed=closed, dashed=not fitted))
        targets.append(PickTarget(target, vertices, connected=True, filled=closed, priority=2, tooltip=title,
                                  open_actions=open_actions, region_selectable=region_selectable))
        if closed and fitted:
            mesh = PolyData(vertices, faces=np.r_[len(vertices), np.arange(len(vertices))])
            meshes.append(MeshMark(key, mesh, colour, opacity=FACE_FILL_OPACITY, front=True))
    return strokes, meshes, targets
