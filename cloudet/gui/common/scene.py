"""Paint a typed scene and update selected styles by actor identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
from pyvista import Arrow as ArrowMesh
from pyvista import Color, Line, lines_from_points

from cloudet.core.se3 import transform_rows
from cloudet.register.constants import FOCUS_HALF_MM

from .foreground import Foreground
from .scene_content import CameraFit, SceneContent

ACTOR_PREFIX = "n2_"  # Keep the plotter's established names for consumers.
SECTION_COLOURS = ("#111111", "#7c3aed")  # Registered u and v section lines.


@dataclass(frozen=True, eq=False)
class SceneData:
    """Scene content and the current set of available scan clouds."""

    content: SceneContent
    scans: tuple[str, ...]
    points: Mapping[str, np.ndarray]
    transforms: Mapping[str, np.ndarray]
    scan_colour: Callable[[str], str]


class Scene:
    """Own the actors for one plotter, indexed by the scene's stable keys."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.foreground = Foreground(plotter)
        self._names = {}
        self._items = {}
        self._overlays = []

    def draw(self, data, overlay):
        """Replace the scene and fit its camera as requested."""
        self.draw_overlay(())
        for key in tuple(self._names):
            self._remove(key)
        self._draw(data)
        self._fit_camera(data)
        self.foreground.reset_clipping()
        self.draw_overlay(overlay)
        self.plotter.render()

    def restyle(self, data):
        """Update the visible selection without moving the camera."""
        self._draw(data)
        self.plotter.render()

    def _draw(self, data):
        expected = set()
        content = data.content
        self._draw_scans(data, expected)
        self._draw_clouds(content.clouds, expected)
        self._draw_points(content.points, expected)
        self._draw_arrows(content.arrows, expected)
        self._draw_strokes("poly", content.strokes, expected)
        self._draw_strokes("tip", content.tips, expected)
        self._draw_strokes("line", content.lines, expected)
        for key in self._names.keys() - expected:
            self._remove(key)

    def _remove(self, key):
        for name in self._names.pop(key, ()):
            self.foreground.remove(name)
        self._items.pop(key, None)

    def _name(self, category, key, index):
        existing = self._names.get(key)
        if existing:
            return existing[0]
        candidate = f"{ACTOR_PREFIX}{category}{index}"
        if any(candidate in names for names in self._names.values()):
            candidate = f"{candidate}_{key!r}"
        return candidate

    def _register(self, key, names, item):
        self._names[key] = names
        self._items[key] = item

    def _actor(self, name):
        actor = self.foreground.actors.get(name)
        return actor if actor is not None else self.plotter.actors.get(name)

    def _point_actor(self, name, points, colour, size, *, opacity=1.0, front=False, sphere=False):
        actor = self.plotter.add_points(points, name=name, color=colour, point_size=size, opacity=opacity,
                                        render_points_as_spheres=sphere, reset_camera=False,
                                        pickable=False, render=False)
        if front:
            self.foreground.put(name, actor)

    def _point_style(self, name, colour, size, opacity=None):
        actor = self._actor(name)
        prop = actor.GetProperty()
        prop.SetColor(*Color(colour).float_rgb)
        prop.SetPointSize(size)
        if opacity is not None:
            prop.SetOpacity(opacity)

    def _draw_scans(self, data, expected):
        content = data.content
        for scan in data.scans:
            points = data.points.get(scan)
            if points is None or not len(points) or (not content.own_axes and scan not in data.transforms):
                continue
            transform = np.eye(4) if content.own_axes else np.asarray(data.transforms[scan], float)
            selected = scan == content.selected_scan
            colour = ((content.selected_scan_colour or data.scan_colour(scan)) if selected else
                      (content.uniform_scan_colour or data.scan_colour(scan)))
            key = ("scan", scan)
            expected.add(key)
            name = f"{ACTOR_PREFIX}scan_{scan}"
            size = 3 if selected else 2
            prior = self._items.get(key)
            if (prior is not None and prior[0] is points and prior[1] == content.scan_stride
                    and np.array_equal(prior[2], transform)):
                if prior[3:] != (colour, size, content.scan_opacity):
                    self._point_style(name, colour, size, content.scan_opacity)
            else:
                self._remove(key)
                xyz = transform_rows(transform, points[::content.scan_stride])
                self._point_actor(name, xyz, colour, size, opacity=content.scan_opacity)
            self._register(key, (name,), (points, content.scan_stride, transform, colour, size, content.scan_opacity))

    def _draw_clouds(self, clouds, expected):
        for index, cloud in enumerate(clouds):
            key = ("cloud", cloud.key)
            expected.add(key)
            name = self._name("cloud", key, index)
            prior = self._items.get(key)
            if prior is not None and prior.front == cloud.front and np.array_equal(prior.points, cloud.points):
                if (prior.colour, prior.size) != (cloud.colour, cloud.size):
                    self._point_style(name, cloud.colour, cloud.size)
            else:
                self._remove(key)
                self._point_actor(name, np.asarray(cloud.points, float), cloud.colour, cloud.size, front=cloud.front)
            self._register(key, (name,), cloud)

    def _draw_points(self, points, expected):
        separate_labels = []
        for index, point in enumerate(points):
            key = ("point", point.key)
            expected.add(key)
            name = self._name("pt", key, index)
            if point.symbol is not None:
                self._symbol(point, key, name)
            else:
                self._spatial_point(point, key, name)
                if not point.bare_label:
                    separate_labels.append(point)
        if separate_labels:
            self._point_labels(tuple(separate_labels), expected)

    def _symbol(self, point, key, name):
        prior = self._items.get(key)
        if (prior is not None
                and (prior.colour, prior.label, prior.symbol, prior.point_size)
                == (point.colour, point.label, point.symbol, point.point_size)
                and np.array_equal(prior.position, point.position)):
            return
        self._remove(key)
        self.foreground.labelled_mark(name, point.position, point.colour, point.label, point.symbol, point.point_size)
        self._register(key, (name, f"{name}-outline", f"{name}-label"), point)

    def _spatial_point(self, point, key, name):
        prior = self._items.get(key)
        label_name = f"{name}-label"
        keep = (prior is not None and prior.front == point.front and prior.bare_label == point.bare_label
                and np.array_equal(prior.position, point.position) and prior.label == point.label)
        if keep:
            if (prior.colour, prior.size) != (point.colour, point.size):
                self._point_style(name, point.colour, point.point_size)
                if point.bare_label:
                    self.foreground.actors[label_name].GetTextProperty().SetColor(*Color(point.colour).float_rgb)
        else:
            self._remove(key)
            self._point_actor(name, np.asarray(point.position, float)[None], point.colour, point.point_size,
                              front=point.front, sphere=True)
            if point.bare_label:
                self.foreground.label(label_name, point.position, point.label, (6, 5), colour=Color(point.colour).float_rgb)
        self._register(key, (name, label_name) if point.bare_label else (name,), point)

    def _point_labels(self, points, expected):
        key = ("labels",)
        expected.add(key)
        prior = self._items.get(key, ())
        geometry = tuple((tuple(point.position), point.label, point.front) for point in points)
        if prior == geometry:
            return
        self._remove(key)
        name = f"{ACTOR_PREFIX}labels"
        actor = self.plotter.add_point_labels(np.array([point.position for point in points], float),
                                              [point.label for point in points],
                                              name=name, font_size=11, shape_opacity=0.6, always_visible=True,
                                              show_points=False, reset_camera=False, render=False)
        if any(point.front for point in points):
            self.foreground.put(f"{name}-labels", actor)
        self._register(key, (f"{name}-labels", f"{name}-points"), geometry)

    def _draw_arrows(self, arrows, expected):
        for index, arrow in enumerate(arrows):
            direction = np.asarray(arrow.end, float) - np.asarray(arrow.start, float)
            length = np.linalg.norm(direction)
            if length <= 0:
                continue
            key = ("arrow", arrow.key)
            expected.add(key)
            name = self._name("arrow", key, index)
            prior = self._items.get(key)
            if (prior is not None and prior.width == arrow.width
                    and np.array_equal(prior.start, arrow.start) and np.array_equal(prior.end, arrow.end)):
                if prior.colour != arrow.colour:
                    self._actor(name).GetProperty().SetColor(*Color(arrow.colour).float_rgb)
            else:
                self._remove(key)
                mesh = ArrowMesh(start=np.asarray(arrow.start, float), direction=direction, scale=float(length),
                                 tip_length=0.2, shaft_radius=0.02 * arrow.width, tip_radius=0.06 * arrow.width)
                actor = self.plotter.add_mesh(mesh, name=name, color=arrow.colour, reset_camera=False,
                                              pickable=False, render=False)
                self.foreground.put(name, actor)
            self._register(key, (name,), arrow)

    def _draw_strokes(self, category, strokes, expected):
        for index, stroke in enumerate(strokes):
            if len(stroke.points) < 2:
                continue
            key = (category, stroke.key)
            name = self._name(category, key, index)
            expected.add(key)
            prior = self._items.get(key)
            if (prior is not None and (prior.front, prior.closed) == (stroke.front, stroke.closed)
                    and np.array_equal(prior.points, stroke.points)):
                if (prior.colour, prior.width) != (stroke.colour, stroke.width):
                    prop = self._actor(name).GetProperty()
                    prop.SetLineWidth(stroke.width)
                    prop.SetColor(*Color(stroke.colour).float_rgb)
            else:
                self._remove(key)
                mesh = (Line(*stroke.points) if category == "line" else
                        lines_from_points(np.asarray(stroke.points, float), close=stroke.closed))
                options = {"lighting": False} if category == "tip" else {}
                actor = self.plotter.add_mesh(mesh, name=name, color=stroke.colour, line_width=stroke.width,
                                              reset_camera=False, pickable=False, render=False, **options)
                if stroke.front:
                    self.foreground.put(name, actor)
            self._register(key, (name,), stroke)

    def draw_overlay(self, lines):
        """Update the section lines without changing anything else in view."""
        for name in self._overlays:
            self.plotter.remove_actor(name, render=False)
        self._overlays = []
        for index, points in enumerate(lines):
            if len(points) >= 2:
                name = f"{ACTOR_PREFIX}ovl{index}"
                self.plotter.add_mesh(lines_from_points(points), name=name,
                                      color=SECTION_COLOURS[index % len(SECTION_COLOURS)], line_width=4,
                                      reset_camera=False, pickable=False, render=False)
                self._overlays.append(name)

    def _fit_camera(self, data):
        content = data.content
        if content.focus_point is not None:
            self._fit_at(np.asarray(content.focus_point, float))
        elif content.fit is CameraFit.MARKS and content.points:
            self._fit_at(np.mean([np.asarray(point.position, float) for point in content.points], axis=0))
        elif content.fit is CameraFit.SCANS or (content.fit is CameraFit.MARKS and data.scans):
            self.plotter.reset_camera(render=False)

    def _fit_at(self, point):
        low, high = point - FOCUS_HALF_MM, point + FOCUS_HALF_MM
        bounds = tuple(np.column_stack((low, high)).ravel())
        self.plotter.reset_camera(bounds=bounds, render=False)
