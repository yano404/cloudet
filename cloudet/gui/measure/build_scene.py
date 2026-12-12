"""Draw survey constructions and selectable operands in the common scene."""

import numpy as np
from pyvista import PolyData

from cloudet.core.plane_geometry import inplane_basis
from cloudet.gui.common.scene_content import Arrow, LabelledPoint, MeshMark, PickTarget, Stroke
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.measure.geometry import line_segment_points, plane_patch_corners


GEOMETRY_COLOUR = "#193b78"  # Completed constructions and their values.
SELECTED_COLOUR = "#b45309"  # The active constructed quantity and the operands in use.
PREVIEW_COLOUR = "#1b7267"  # The result of the pending operation.
MARK_SCALE_MM = 120.  # Extent of a local plane or line used only for display.
ANGLE_RADIUS_MM = 50.  # Radius of the illustrated angle in the survey frame.
ANGLE_SAMPLES = 28  # Keep the illustrated curve smooth during rotation.
WIDTH_LABEL_OFFSET = 0.35  # Move a width dimension away from the centre, relative to its observation.
EXPORT_MARK_OFFSET = np.array([.10, .10, .0]) * MARK_SCALE_MM  # Separate export marks from their geometry anchors.
WIDTH_LABEL_ROWS = (-40, -21, 20)  # Separate width labels around their common anchor.
WIDTH_LABEL_RIGHT = 35  # Move the width labels past the centre marker in screen pixels.
MARK_WIDTH = 2  # Outline width in screen pixels.
ACTIVE_WIDTH = 4  # Make the chosen quantity distinct without moving the view.


class BuildScene:
    """Collect drawing inputs without replacing the underlying scan actors."""

    def __init__(self, display):
        self.display = display
        self.strokes = []
        self.meshes = []
        self.points = []
        self.arrows = []
        self.targets = []

    def _draw_path(self, key, points, colour, width, *, closed=False):
        vertices = self.display(points)
        self.strokes.append(Stroke(key, vertices, colour, width, front=True, closed=closed))
        if key is not None:
            if closed:
                vertices = np.vstack((vertices, vertices[0]))
            return vertices
        return None

    def shape(self, identity, name, shape, *, selected=False, preview=False, marked=False, sigma=None, approved=False,
              width_label=None, selectable=True, exportable=True):
        """Add one construction and the click targets of its visible geometry."""
        colour = PREVIEW_COLOUR if preview else SELECTED_COLOUR if selected else GEOMETRY_COLOUR
        width = ACTIVE_WIDTH if selected or preview else MARK_WIDTH
        key = None if preview else ("quantity", identity)
        kind, centre = shape.kind, shape.anchor
        width_axis = width_label[0] if width_label is not None else None
        if kind == "plane":
            vertices = plane_patch_corners(shape.value, center=centre, size_mm=MARK_SCALE_MM)
            target = self._draw_path(key, vertices, colour, width, closed=True)
            mesh = PolyData(self.display(vertices), faces=np.array([4, 0, 1, 2, 3]))
            self.meshes.append(MeshMark(key, mesh, colour, opacity=.15, front=True))
        elif kind == "line":
            vertices = line_segment_points(shape.value, center=centre, half_length_mm=MARK_SCALE_MM / 2)
            target = self._draw_path(key, vertices, colour, width)
        elif kind == "point":
            target = self.display(centre[None])
        else:
            target, centre = self._dimension(key, shape, colour, width, width_axis)
        label = name if shape.amount is not None or kind == "point" or selected or preview else ""
        if shape.amount is not None:
            error = "" if sigma is None else f" ± {sigma[0]:.0f} {sigma[1]}"
            label += f" · {shape.amount:.3f} {shape.unit}{error}"
        if approved:
            label += " ✓"
        if width_label is not None:
            _, anchor = width_label
            offset = (WIDTH_LABEL_RIGHT, WIDTH_LABEL_ROWS[width_axis])
            self.points.append(LabelledPoint(("width value", identity), self.display(anchor), colour, label,
                                             symbol="label", front=True, label_offset=offset))
            label = ""
        self.points.append(LabelledPoint(key, self.display(centre), colour, label, size=7, symbol="circle", front=True))
        if key is not None and selectable:
            selection = SceneItem(SceneItemKind.QUANTITY, identity)
            self.targets.append(PickTarget(selection, target, connected=kind != "point", filled=kind == "plane",
                                           priority={"point": 0, "plane": 2}.get(kind, 1), tooltip=name))
        if key is not None and exportable:
            mark = self.display(centre + EXPORT_MARK_OFFSET)
            export_key = ("export", identity)
            self.points.append(LabelledPoint(export_key, mark, colour, "", size=5,
                                             symbol="checked_box" if marked else "box", front=True))
            selection = SceneItem(SceneItemKind.EXPORT_MARK, identity)
            self.targets.append(PickTarget(selection, mark[None], tooltip=f"Include {name} in the export"))

    def _dimension(self, key, shape, colour, width, width_axis):
        if shape.kind == "distance":
            ends = np.vstack(shape.value)
            centre = shape.anchor
            if width_axis is not None:
                shift = np.eye(3)[(width_axis + 1) % 3] * max(MARK_SCALE_MM, shape.amount) * WIDTH_LABEL_OFFSET
                shifted = ends + shift
                for index, (source, target) in enumerate(zip(ends, shifted)):
                    self._draw_path((key, "extension", index), np.vstack((source, target)), colour, MARK_WIDTH)
                ends, centre = shifted, centre + shift
            start, stop = self.display(ends)
            self.arrows.extend((Arrow((key, 0), start, stop, colour, width),
                                Arrow((key, 1), stop, start, colour, width)))
            return np.array([start, stop]), centre
        first, second = shape.value
        if first @ second < 0:
            second = -second
        perpendicular = second - (second @ first) * first
        magnitude = float(np.linalg.norm(perpendicular))
        direction = perpendicular / magnitude if magnitude else inplane_basis(first)[0]
        radians = np.linspace(0, np.radians(shape.amount), ANGLE_SAMPLES)
        arc = shape.anchor + ANGLE_RADIUS_MM * (np.cos(radians[:, None]) * first + np.sin(radians[:, None]) * direction)
        self._draw_path((key, "axis"), np.vstack((arc[0], shape.anchor, arc[-1])), colour, width)
        points = self._draw_path(key, arc, colour, width)
        return points, arc[len(arc) // 2]

    def operand(self, index, anchor):
        """Mark the pick order next to the chosen geometry."""
        self.points.append(LabelledPoint(("operand", index), self.display(anchor), SELECTED_COLOUR, str(index),
                                         size=8, symbol="circle", front=True))
