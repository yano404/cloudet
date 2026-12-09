"""Paint the selected point clouds and marks in a VTK scene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloudet.core.se3 import transform_rows
from cloudet.register.constants import FOCUS_HALF_MM

from .foreground import Foreground

# Preserve existing actor names for consumers of the plotter.
ACTOR_PREFIX = "n2_"
# Colour of the two section lines in a Review scene.
SECTION_COLOURS = ("#111111", "#7c3aed")


@dataclass(frozen=True)
class SceneData:
    """The scene requested by a pane and the available display clouds."""

    options: dict
    scans: tuple
    points: dict
    transforms: dict
    scan_colour: object


class Scene:
    """Own the point and mark actors for one plotter."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.foreground = Foreground(plotter)

    def draw(self, data, overlay):
        """Replace the view, adjusting its camera where the pane requests it."""
        _SceneUpdate(self, data).draw(overlay)

    def restyle(self, data, previous, overlay):
        """Keep the camera and clouds while updating the selected mark."""
        _SceneUpdate(self, data, prior=previous or {}).draw(overlay)

    def draw_overlay(self, lines):
        """Redraw the Review section lines above the current scene."""
        from pyvista import lines_from_points

        prefix = ACTOR_PREFIX + "ovl"
        plotter = self.plotter
        for name in list(plotter.actors):
            if str(name).startswith(prefix):
                plotter.remove_actor(name, render=False)
        for index, points in enumerate(lines):
            if len(points) >= 2:
                plotter.add_mesh(lines_from_points(points), name=f"{prefix}{index}",
                                 color=SECTION_COLOURS[index % len(SECTION_COLOURS)],
                                 line_width=4, reset_camera=False, pickable=False, render=False)


class _SceneUpdate:
    """Paint a full scene or apply a selection change to its actors."""

    def __init__(self, scene, data, *, prior=None):
        self.scene = scene
        self.plotter = scene.plotter
        self.foreground = scene.foreground
        self.data = data
        self.options = data.options
        self.prior = prior
        self.same_moves = (prior is not None and self.options.get("comparison_moves") is not None
                           and self.options["comparison_moves"] is prior.get("comparison_moves"))

    def draw(self, overlay):
        self._remove_replaced_actors()
        self._draw_scans()
        self._draw_clouds()
        self._draw_points()
        self._draw_moves()
        self._draw_lines()
        if self.prior is None:
            self._fit_camera()
            self.foreground.reset_clipping()
        self.scene.draw_overlay(overlay)
        self.plotter.render()

    def _remove_replaced_actors(self):
        keep = ("scan_", "cloud", "pt", "labels")
        if self.same_moves:
            keep += ("arrow", "poly", "tip")
        keep = tuple(ACTOR_PREFIX + kind for kind in keep)
        for name in [*self.plotter.actors, *self.foreground.actors]:
            if str(name).startswith(ACTOR_PREFIX) and (self.prior is None or not str(name).startswith(keep)):
                self.foreground.remove(name)

    def _restyle_actor(self, name, colour, size, opacity=None):
        from pyvista import Color

        if self.prior is None:
            return False
        actor = self.foreground.actors.get(name)
        if actor is None:
            actor = self.plotter.actors.get(name)
        if actor is None:
            return False
        prop = actor.GetProperty()
        prop.SetColor(*Color(colour).float_rgb)
        prop.SetPointSize(size)
        if opacity is not None:
            prop.SetOpacity(opacity)
        return True

    def _draw_scans(self):
        own_frame = self.options.get("own")
        grey, chosen = self.options.get("scan_colour"), self.options.get("highlight")
        stride = self.options.get("scan_stride", 1)
        for scan in self.data.scans:
            points = self.data.points.get(scan)
            if points is None or not len(points) or (not own_frame and scan not in self.data.transforms):
                continue
            transform = np.eye(4) if own_frame else np.asarray(self.data.transforms[scan], float)
            if scan == chosen:
                colour = self.options.get("selected_scan_colour") or self.data.scan_colour(scan)
            else:
                colour = self.data.scan_colour(scan) if grey is None else grey
            name, size = f"{ACTOR_PREFIX}scan_{scan}", 3 if scan == chosen else 2
            opacity = float(self.options.get("scan_opacity", 0.5))
            if not self._restyle_actor(name, colour, size, opacity):
                self.plotter.add_points(transform_rows(transform, points[::stride]), name=name, color=colour,
                                        point_size=size, opacity=opacity, reset_camera=False,
                                        pickable=False, render=False)

    def _draw_clouds(self):
        front = self.options.get("front_clouds", ())
        for index, (xyz, colour, size) in enumerate(self.options.get("clouds", [])):
            name = f"{ACTOR_PREFIX}cloud{index}"
            if not self._restyle_actor(name, colour, size):
                actor = self.plotter.add_points(np.asarray(xyz, float), name=name, color=colour, point_size=size,
                                                reset_camera=False, pickable=False, render=False)
                if index in front:
                    self.foreground.put(name, actor)

    def _draw_points(self):
        points = self.options.get("points", [])
        symbols = self.options.get("point_symbols")
        if symbols:
            self._draw_symbols(points, symbols)
        elif points:
            self._draw_point_actors(points)

    def _draw_symbols(self, points, symbols):
        for index, ((point, colour, label), symbol) in enumerate(zip(points, symbols)):
            name = f"{ACTOR_PREFIX}pt{index}"
            radius = self.options.get("point_sizes", {}).get(index, 4)
            if self.prior and name in self.foreground.actors:
                if (self.prior["points"][index][1:] == (colour, label)
                        and self.prior.get("point_sizes", {}).get(index, 4) == radius):
                    continue
                for old in (name, f"{name}-outline", f"{name}-label"):
                    self.foreground.remove(old)
            self.foreground.labelled_mark(name, point, colour, label, symbol, radius)

    def _draw_point_actors(self, points):
        front = self.options.get("front_marks")
        compare = self.options.get("comparison")
        for index, (point, colour, label) in enumerate(points):
            name = f"{ACTOR_PREFIX}pt{index}"
            size = self.options.get("point_sizes", {}).get(index, 22)
            if not self._restyle_actor(name, colour, size):
                actor = self.plotter.add_points(np.asarray(point, float)[None], name=name,
                                                color=colour, point_size=size, render_points_as_spheres=True,
                                                reset_camera=False, pickable=False, render=False)
                if front:
                    self.foreground.put(name, actor)
            if compare:
                self._label_comparison_point(f"{name}-label", point, colour, label)
        if self.prior is None and not compare:
            actor = self.plotter.add_point_labels(np.array([point for point, _, _ in points], float),
                                                  [label for _, _, label in points],
                                                  name=f"{ACTOR_PREFIX}labels", font_size=11, shape_opacity=0.6,
                                                  always_visible=True, show_points=False,
                                                  reset_camera=False, render=False)
            if front:
                self.foreground.put(f"{ACTOR_PREFIX}labels-labels", actor)

    def _label_comparison_point(self, name, point, colour, label):
        from pyvista import Color

        rgb = Color(colour).float_rgb
        if name in self.foreground.actors:
            self.foreground.actors[name].GetTextProperty().SetColor(*rgb)
        else:
            self.foreground.label(name, point, label, (6, 5), colour=rgb)

    def _draw_moves(self):
        self._draw_arrows()
        self._draw_arcs()
        self._draw_arrowheads()

    def _draw_arrows(self):
        from pyvista import Arrow

        for index, arrow in enumerate(self.options.get("arrows", [])):
            start, stop, colour = arrow[:3]
            width = float(arrow[3]) if len(arrow) > 3 else 1.0
            name = f"{ACTOR_PREFIX}arrow{index}"
            if self.same_moves:
                if arrow[2:] == self.prior["arrows"][index][2:]:
                    continue
                self.foreground.remove(name)
            direction = np.asarray(stop, float) - np.asarray(start, float)
            length = np.linalg.norm(direction)
            if length > 0:
                mesh = Arrow(start=np.asarray(start, float), direction=direction, scale=float(length),
                             tip_length=0.2, shaft_radius=0.02 * width, tip_radius=0.06 * width)
                actor = self.plotter.add_mesh(mesh, name=name, color=colour, reset_camera=False,
                                              pickable=False, render=False)
                self.foreground.put(name, actor)

    def _draw_arcs(self):
        from pyvista import Color, lines_from_points

        for index, (points, colour, width) in enumerate(self.options.get("polylines", [])):
            name = f"{ACTOR_PREFIX}poly{index}"
            if self.same_moves and name in self.foreground.actors:
                prop = self.foreground.actors[name].GetProperty()
                prop.SetLineWidth(width)
                prop.SetColor(*Color(colour).float_rgb)
                continue
            points = np.asarray(points, float)
            if len(points) >= 2:
                actor = self.plotter.add_mesh(lines_from_points(points), name=name, color=colour, line_width=width,
                                              reset_camera=False, pickable=False, render=False)
                self.foreground.put(name, actor)

    def _draw_arrowheads(self):
        from pyvista import lines_from_points

        for index, (vertices, colour, selected) in enumerate(self.options.get("arrowheads", [])):
            name = f"{ACTOR_PREFIX}tip{index}"
            if self.same_moves and self.prior["arrowheads"][index][1:] == (colour, selected):
                continue
            self.foreground.remove(name)
            actor = self.plotter.add_mesh(lines_from_points(vertices, close=True), name=name, color=colour,
                                          line_width=2.5 if selected else 1.25, lighting=False,
                                          reset_camera=False, pickable=False, render=False)
            self.foreground.put(name, actor)

    def _draw_lines(self):
        from pyvista import Line

        for index, (start, stop) in enumerate(self.options.get("lines", [])):
            self.plotter.add_mesh(Line(np.asarray(start, float), np.asarray(stop, float)),
                                  name=f"{ACTOR_PREFIX}line{index}", color="black", line_width=3,
                                  reset_camera=False, pickable=False, render=False)

    def _fit_camera(self):
        if not self.options:
            return
        points = self.options.get("points", [])
        focus = self.options.get("focus_point")
        keep_camera = self.options.get("keep_camera")
        if focus is not None:
            self._fit_at(np.asarray(focus, float))
        elif points and self.options.get("fit") == "points" and not keep_camera:
            self._fit_at(np.mean([np.asarray(point, float) for point, _, _ in points], axis=0))
        elif (self.data.scans or self.options.get("fit") == "all") and not keep_camera:
            self.plotter.reset_camera(render=False)

    def _fit_at(self, point):
        low, high = point - FOCUS_HALF_MM, point + FOCUS_HALF_MM
        self.plotter.reset_camera(bounds=(low[0], high[0], low[1], high[1], low[2], high[2]), render=False)
