"""Draw world-anchored marks above the point clouds."""

from __future__ import annotations

import numpy as np

# Number of straight segments in a round screen glyph.
GLYPH_SEGMENTS = 24
# Screen radius in pixels at which the marker outline gets wider.
LARGE_GLYPH_RADIUS = 7


class Foreground:
    """Manage marks in an independent depth layer sharing the scene camera."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.renderer = None
        self.actors = {}

    def put(self, name, actor):
        """Transfer an actor into the foreground layer."""
        if self.renderer is None:
            # Load VTK only when drawing into a real scene.
            from vtkmodules.vtkRenderingCore import vtkRenderer

            self.renderer = vtkRenderer()
            self.renderer.SetLayer(1)
            self.renderer.InteractiveOff()
            self.renderer.SetPreserveDepthBuffer(False)
            window = self.plotter.ren_win
            window.SetNumberOfLayers(max(2, window.GetNumberOfLayers()))
            window.AddRenderer(self.renderer)
        self.renderer.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        self.plotter.renderer.RemoveViewProp(actor)
        self.renderer.AddViewProp(actor)
        self.actors[name] = actor

    def remove(self, name):
        """Remove an actor from whichever scene layer owns it."""
        actor = self.actors.pop(name, None)
        if actor is not None:
            self.renderer.RemoveViewProp(actor)
        else:
            self.plotter.remove_actor(name, render=False)

    def labelled_mark(self, name, point, colour, label, symbol, radius, offset=None):
        """Draw a label and its optional fixed-size glyph."""
        if symbol == "label":
            self.label(f"{name}-label", point, label, offset or (0, 0))
            return
        # Geometry bindings are only needed once a view draws these marks.
        from pyvista import Color, PolyData, lines_from_points

        white = (1., 1., 1.)
        rgb = Color(colour).float_rgb
        width = 3 if radius >= LARGE_GLYPH_RADIUS else 2
        if symbol == "cross":
            path = radius * np.array([[-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.], [1., -1., 0.]])
            shape = PolyData(path, lines=[2, 0, 1, 2, 2, 3])
            self._glyph(shape, point, f"{name}-outline", white, width + 3)
        elif symbol in ("box", "checked_box", "filled_box"):
            square = radius * np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
            face = [4, 0, 1, 2, 3]
            border = (1 + width / (2 * radius)) * square if symbol == "filled_box" else square
            self._glyph(PolyData(border, faces=face), point, f"{name}-outline", white, 1)
            if symbol == "filled_box":
                shape = PolyData(square, faces=face)
            else:
                path, lines = square, [5, 0, 1, 2, 3, 0]
                if symbol == "checked_box":
                    tick = radius * np.array([[-.65, .05, 0.], [-.22, -.42, 0.], [.71, .61, 0.]])
                    path = np.vstack((path, tick))
                    lines.extend((3, 4, 5, 6))
                shape = PolyData(path, lines=lines)
        else:
            angle = np.linspace(0, 2 * np.pi, GLYPH_SEGMENTS, endpoint=False)
            ring = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
            face = [len(ring), *range(len(ring))]
            outline = PolyData((radius + width / 2 + 1) * ring, faces=face)
            self._glyph(outline, point, f"{name}-outline", white, 1)
            shape = (PolyData(radius * ring, faces=face) if symbol == "filled_circle"
                     else lines_from_points(radius * ring, close=True))
        self._glyph(shape, point, name, rgb, width)
        self.label(f"{name}-label", point, label, offset or (int(radius) + 3, int(radius) // 2))

    def _glyph(self, shape, point, name, colour, width):
        # Keep the VTK actor dependency within the drawing path.
        from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D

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
        # Keep the VTK actor dependency within the drawing path.
        from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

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
