"""Draw world-anchored marks above the point clouds."""

from __future__ import annotations

import numpy as np
from pyvista import Color, PolyData, lines_from_points
from vtkmodules.vtkRenderingCore import vtkActor2D, vtkBillboardTextActor3D, vtkPolyDataMapper2D, vtkRenderer

from .foreground_label_layout import ForegroundLabelLayout

# Number of straight segments in a round screen glyph.
GLYPH_SEGMENTS = 24
# Screen radius in pixels at which the marker outline gets wider.
LARGE_GLYPH_RADIUS = 7
# Extra clearance past the outline to keep label backgrounds off the symbol.
GLYPH_LABEL_CLEARANCE = 2


class Foreground:
    """Manage marks in an independent depth layer sharing the scene camera."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.renderer = None
        self.actors = {}
        self._label_layout = ForegroundLabelLayout()

    def put(self, name, actor):
        """Transfer an actor into the foreground layer."""
        if self.renderer is None:
            self.renderer = vtkRenderer()
            self.renderer.SetLayer(1)
            self.renderer.InteractiveOff()
            self.renderer.SetPreserveDepthBuffer(False)
            self.renderer.AddObserver("StartEvent", self._label_layout.place_on_render)
            window = self.plotter.ren_win
            window.SetNumberOfLayers(max(2, window.GetNumberOfLayers()))
            window.AddRenderer(self.renderer)
        self.renderer.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        self.plotter.renderer.RemoveViewProp(actor)
        self.renderer.AddViewProp(actor)
        self.actors[name] = actor

    def remove(self, name):
        """Remove an actor from whichever scene layer owns it."""
        self._label_layout.forget_actor(name)
        actor = self.actors.pop(name, None)
        if actor is not None:
            self.renderer.RemoveViewProp(actor)
        else:
            self.plotter.remove_actor(name, render=False)

    def labelled_mark(self, name, mark):
        """Draw a label and its optional fixed-size glyph."""
        point, label, symbol = mark.position, mark.label, mark.symbol
        offset = mark.label_offset
        label_name = f"{name}-label"
        if symbol == "label":
            preferred = offset or (0, 0)
            actor = self.label(label_name, point, label, preferred)
            if mark.avoid_symbols:
                self._label_layout.track_label(label_name, actor, preferred)
            return
        white = (1., 1., 1.)
        rgb = Color(mark.colour).float_rgb
        radius = mark.point_size
        width = 3 if radius >= LARGE_GLYPH_RADIUS else 2
        if symbol == "cross":
            path = radius * np.array([[-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.], [1., -1., 0.]])
            shape = PolyData(path, lines=[2, 0, 1, 2, 2, 3])
            self._glyph(shape, point, f"{name}-outline", white, width + 3)
        elif symbol == "filled_box":
            square = radius * np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
            face = [4, 0, 1, 2, 3]
            border = (1 + width / (2 * radius)) * square
            self._glyph(PolyData(border, faces=face), point, f"{name}-outline", white, 1)
            shape = PolyData(square, faces=face)
        else:
            angle = np.linspace(0, 2 * np.pi, GLYPH_SEGMENTS, endpoint=False)
            ring = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
            face = [len(ring), *range(len(ring))]
            outline = PolyData((radius + width / 2 + 1) * ring, faces=face)
            self._glyph(outline, point, f"{name}-outline", white, 1)
            shape = (PolyData(radius * ring, faces=face) if symbol == "filled_circle"
                     else lines_from_points(radius * ring, close=True))
        self._glyph(shape, point, name, rgb, width)
        outline = radius + (width + 3) / 2
        self._label_layout.track_symbol(name, point, outline + GLYPH_LABEL_CLEARANCE)
        preferred = offset or (int(radius) + 3, int(radius) // 2)
        actor = self.label(label_name, point, label, preferred)
        if mark.avoid_symbols:
            self._label_layout.track_label(label_name, actor, preferred)

    def _glyph(self, shape, point, name, colour, width):
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(shape)
        glyph = vtkActor2D()
        glyph.SetMapper(mapper)
        anchor = glyph.GetPositionCoordinate()
        anchor.SetCoordinateSystemToWorld()
        anchor.SetValue(*point)
        glyph.GetProperty().SetColor(*colour)
        glyph.GetProperty().SetLineWidth(width)
        glyph.PickableOff()
        self.put(name, glyph)

    def label(self, name, point, label, offset, colour=None):
        """Anchor a label in world coordinates with a screen-space offset."""
        text = vtkBillboardTextActor3D()
        text.SetPosition(*point)
        text.SetDisplayOffset(*offset)
        text.SetInput(label)
        style = text.GetTextProperty()
        style.SetFontSize(13)
        style.SetBold(True)
        style.SetColor(*(colour if colour is not None else (0., 0., 0.)))
        if colour is None:
            style.SetBackgroundColor(1., 1., 1.)
            style.SetBackgroundOpacity(0.95)
        text.PickableOff()
        self.put(name, text)
        return text

    def reset_clipping(self):
        """Include the foreground's bounds when setting the clipping planes."""
        if not self.actors:
            return
        background = self.plotter.renderer
        bounds = np.asarray([background.ComputeVisiblePropBounds(), self.renderer.ComputeVisiblePropBounds()])
        bounds = bounds[np.all(bounds[:, ::2] <= bounds[:, 1::2], axis=1)]
        if len(bounds):
            limits = np.column_stack((bounds[:, ::2].min(axis=0), bounds[:, 1::2].max(axis=0)))
            background.ResetCameraClippingRange(*limits.ravel())
