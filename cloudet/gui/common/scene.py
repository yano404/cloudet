"""Paint a typed scene and update selected styles by actor identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
from pyvista import Arrow as ArrowMesh
from pyvista import Color, Line, line_segments_from_points, lines_from_points

from cloudet.core.se3 import transform_rows

from .foreground import Foreground
from .scene_content import CameraFit, SceneContent, ScreenLabels

# Half-width of the region displayed around a Registration marker (mm).
FOCUS_HALF_MM = 80.0


HOVER_EDGE_WIDTH = 4  # Emphasize the selectable outline under the pointer.
HOVER_POINT_SIZE = 9  # Keep an isolated selectable point visible under the pointer.

SECTION_COLOURS = ("#111111", "#7c3aed")  # Registered u and v section lines.


@dataclass(frozen=True, eq=False)
class SceneData:
    """Scene content and the current set of available scan clouds."""

    content: SceneContent
    scans: tuple[str, ...]
    points: Mapping[str, np.ndarray]
    transforms: Mapping[str, np.ndarray]
    scan_colour: Callable[[str], str] | None = None


class Scene:
    """Own the actors for one plotter, indexed by the scene's stable keys."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.foreground = Foreground(plotter)
        self._names = {}
        self._items = {}
        self._overlays = []
        self._hovered = ()
        self._actor_revision = 0

    def draw(self, data, overlay):
        """Replace the scene and fit its camera as requested."""
        self.draw_overlay(())
        if data.content.fit is not CameraFit.KEEP and not data.content.retain_scans:
            for key in tuple(self._names):
                self._remove(key)
        content = self._draw(data)
        self._fit_camera(content, data.scans)
        self.foreground.reset_clipping()
        self.draw_overlay(overlay)
        return content

    def restyle(self, data):
        """Return the scene as drawn and whether its actors changed."""
        previous = self._actor_revision
        content = self._draw(data)
        return content, self._actor_revision != previous

    def update(self, data):
        """Update the actors in place while keeping the existing camera."""
        return self._draw(data)

    def _draw(self, data):
        expected = set()
        content = data.content
        self._draw_scans(data, expected)
        if content.scan_annotations is not None:
            content = content.scan_annotations(content, self._scan_extent(expected))
        self._draw_clouds(content.clouds, expected)
        self._draw_meshes(content.meshes, expected)
        self._draw_points(content.points, expected)
        for labels in content.labels:
            self._screen_labels(labels, expected)
        self._draw_arrows(content.arrows, expected)
        self._draw_strokes("poly", content.strokes, expected)
        self._draw_strokes("tip", content.tips, expected)
        self._draw_strokes("line", content.lines, expected)
        for key in self._names.keys() - expected:
            if key[0] == "scan" and key[1] in content.retain_scans:
                actor = self._actor(self._names[key][0])
                if actor.GetVisibility():
                    actor.VisibilityOff()
                    self._actor_revision += 1
            else:
                self._remove(key)
        return content

    def _scan_extent(self, drawn_scans):
        """Find the longest axis of the bounds of the scans just drawn."""
        if not drawn_scans:
            return None
        bounds = np.array([self._actor(self._names[key][0]).GetBounds() for key in drawn_scans])
        return float(np.max(bounds[:, 1::2].max(axis=0) - bounds[:, ::2].min(axis=0)))

    def _remove(self, key):
        names = self._names.pop(key, ())
        for name in names:
            self.foreground.remove(name)
        if names:
            self._actor_revision += 1
        self._items.pop(key, None)

    @staticmethod
    def _name(key):
        return f"scene:{key!r}"

    def actors_for(self, category, identifier):
        """Return the rendered actors belonging to a scene element."""
        return tuple(self._actor(name) for name in self._names.get((category, identifier), ()))

    def _register(self, key, names, item):
        self._names[key] = names
        self._items[key] = item
        self._actor_revision += 1

    def _actor(self, name):
        actor = self.foreground.actors.get(name)
        return actor if actor is not None else self.plotter.actors.get(name)

    def _point_actor(self, name, points, colour, size, *, opacity=1.0, front=False, sphere=False, pickable=False):
        actor = self.plotter.add_points(points, name=name, color=colour, point_size=size, opacity=opacity,
                                        render_points_as_spheres=sphere, reset_camera=False,
                                        pickable=pickable, render=False)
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
            requested_colour = content.selected_scan_colour if selected else content.uniform_scan_colour
            colour = requested_colour or data.scan_colour(scan)
            key = ("scan", scan)
            expected.add(key)
            name = self._name(key)
            size = 3 if selected else 2
            prior = self._items.get(key)
            if (prior is not None and prior[0] is points and prior[1] == content.scan_stride
                    and np.array_equal(prior[2], transform)):
                actor = self._actor(name)
                was_hidden = not actor.GetVisibility()
                if was_hidden:
                    actor.VisibilityOn()
                if prior[3:] != (colour, size, content.scan_opacity):
                    self._point_style(name, colour, size, content.scan_opacity)
                elif not was_hidden:
                    continue
            else:
                self._remove(key)
                xyz = transform_rows(transform, points[::content.scan_stride])
                self._point_actor(name, xyz, colour, size, opacity=content.scan_opacity)
            self._register(key, (name,), (points, content.scan_stride, transform, colour, size, content.scan_opacity))

    def _draw_clouds(self, clouds, expected):
        for cloud in clouds:
            key = ("cloud", cloud.key)
            expected.add(key)
            name = cloud.name or self._name(key)
            prior = self._items.get(key)
            if prior is cloud:
                continue
            if (prior is not None
                    and (prior.front, prior.spheres, prior.pickable, prior.name)
                    == (cloud.front, cloud.spheres, cloud.pickable, cloud.name)
                    and (prior.points is cloud.points or np.array_equal(prior.points, cloud.points))):
                if (prior.colour, prior.size, prior.opacity) != (cloud.colour, cloud.size, cloud.opacity):
                    self._point_style(name, cloud.colour, cloud.size, cloud.opacity)
                else:
                    continue
            else:
                self._remove(key)
                self._point_actor(name, cloud.points, cloud.colour, cloud.size,
                                  opacity=cloud.opacity, front=cloud.front, sphere=cloud.spheres,
                                  pickable=cloud.pickable)
            self._register(key, (name,), cloud)

    def _draw_meshes(self, meshes, expected):
        for mark in meshes:
            key = ("mesh", mark.key)
            expected.add(key)
            prior = self._items.get(key)
            if prior is mark or (prior is not None
                    and (prior.name, prior.colour, prior.style, prior.opacity, prior.width, prior.front)
                    == (mark.name, mark.colour, mark.style, mark.opacity, mark.width, mark.front)
                    and (prior.mesh is mark.mesh or prior.mesh == mark.mesh)):
                continue
            self._remove(key)
            name = mark.name or self._name(key)
            actor = self.plotter.add_mesh(
                mark.mesh, name=name, color=mark.colour, style=mark.style, opacity=mark.opacity,
                line_width=mark.width, reset_camera=False, pickable=False, render=False,
            )
            if mark.front:
                self.foreground.put(name, actor)
            self._register(key, (name,), mark)

    def _draw_points(self, points, expected):
        separate_labels = []
        for point in points:
            key = ("point", point.key)
            expected.add(key)
            name = self._name(key)
            if point.symbol is not None:
                self._symbol(point, key, name)
            else:
                self._spatial_point(point, key, name)
                if not point.bare_label:
                    separate_labels.append(point)
        if separate_labels:
            self._screen_labels(
                ScreenLabels("points", tuple(point.position for point in separate_labels),
                             tuple(point.label for point in separate_labels),
                             front=any(point.front for point in separate_labels), background="rounded_rect"),
                expected,
            )

    def _symbol(self, point, key, name):
        prior = self._items.get(key)
        if (prior is not None
                and (prior.colour, prior.label, prior.symbol, prior.point_size, prior.label_offset)
                == (point.colour, point.label, point.symbol, point.point_size, point.label_offset)
                and np.array_equal(prior.position, point.position)):
            return
        self._remove(key)
        self.foreground.labelled_mark(name, point.position, point.colour, point.label, point.symbol,
                                      point.point_size, point.label_offset)
        self._register(key, (name, f"{name}-outline", f"{name}-label"), point)

    def _spatial_point(self, point, key, name):
        prior = self._items.get(key)
        label_name = f"{name}-label"
        keep = (prior is not None and prior.front == point.front and prior.bare_label == point.bare_label
                and np.array_equal(prior.position, point.position) and prior.label == point.label)
        if keep:
            if (prior.colour, prior.size) == (point.colour, point.size):
                return
            self._point_style(name, point.colour, point.point_size)
            if point.bare_label:
                self.actors_for("point", point.key)[-1].GetTextProperty().SetColor(*Color(point.colour).float_rgb)
        else:
            self._remove(key)
            self._point_actor(name, np.asarray(point.position, float)[None], point.colour, point.point_size,
                              front=point.front, sphere=True)
            if point.bare_label:
                self.foreground.label(label_name, point.position, point.label, (6, 5), colour=Color(point.colour).float_rgb)
        self._register(key, (name, label_name) if point.bare_label else (name,), point)

    def _screen_labels(self, labels, expected):
        key = ("labels", labels.key)
        expected.add(key)
        prior = self._items.get(key, ())
        geometry = (tuple(map(tuple, labels.positions)), labels.labels, labels.front, labels.background)
        if prior == geometry:
            return
        self._remove(key)
        name = self._name(key)
        actor = self.plotter.add_point_labels(np.array(labels.positions, float), list(labels.labels),
                                              name=name, font_size=11, shape=labels.background,
                                              shape_opacity=0.6, always_visible=True, show_points=False,
                                              reset_camera=False, render=False)
        if labels.front:
            self.foreground.put(f"{name}-labels", actor)
        self._register(key, (f"{name}-labels", f"{name}-points"), geometry)

    def _draw_arrows(self, arrows, expected):
        for arrow in arrows:
            direction = np.asarray(arrow.end, float) - np.asarray(arrow.start, float)
            length = np.linalg.norm(direction)
            if length <= 0:
                continue
            key = ("arrow", arrow.key)
            expected.add(key)
            name = self._name(key)
            prior = self._items.get(key)
            if (prior is not None and prior.width == arrow.width
                    and np.array_equal(prior.start, arrow.start) and np.array_equal(prior.end, arrow.end)):
                if prior.colour == arrow.colour:
                    continue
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
        for stroke in strokes:
            if len(stroke.points) < 2:
                continue
            key = (category, stroke.key)
            name = self._name(key)
            expected.add(key)
            prior = self._items.get(key)
            if (prior is not None and (prior.front, prior.closed, prior.dashed) == (stroke.front, stroke.closed, stroke.dashed)
                    and np.array_equal(prior.points, stroke.points)):
                if (prior.colour, prior.width) == (stroke.colour, stroke.width):
                    continue
                prop = self._actor(name).GetProperty()
                prop.SetLineWidth(stroke.width)
                prop.SetColor(*Color(stroke.colour).float_rgb)
            else:
                self._remove(key)
                if stroke.dashed:
                    mesh = _dashed_outline(stroke.points, stroke.closed)
                else:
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
                name = self._name(("section", index))
                self.plotter.add_mesh(lines_from_points(points), name=name,
                                      color=SECTION_COLOURS[index % len(SECTION_COLOURS)], line_width=4,
                                      reset_camera=False, pickable=False, render=False)
                self._overlays.append(name)

    def highlight_marks(self, marks, colour):
        """Change just the outline or point under the pointer."""
        if marks == self._hovered:
            return False
        for index in range(len(self._hovered)):
            self.foreground.remove(self._name(("hover", index)))
        self._hovered = marks
        for index, mark in enumerate(marks):
            name = self._name(("hover", index))
            options = dict(name=name, color=colour, reset_camera=False, pickable=False, render=False)
            if len(mark.points) > 1:
                outline = lines_from_points(np.asarray(mark.points, float), close=mark.filled)
                actor = self.plotter.add_mesh(outline, line_width=HOVER_EDGE_WIDTH, **options)
            else:
                actor = self.plotter.add_points(mark.points, point_size=HOVER_POINT_SIZE, **options)
            self.foreground.put(name, actor)
        return True

    def _fit_camera(self, content, scans):
        if content.focus_point is not None:
            self.focus_at(content.focus_point)
        elif content.fit is CameraFit.SCENE:
            self._fit_scene(content.points)
        elif content.fit is CameraFit.MARKS and content.points:
            self.focus_at(np.mean([np.asarray(point.position, float) for point in content.points], axis=0))
        elif content.fit is CameraFit.SCANS or (content.fit is CameraFit.MARKS and scans):
            self.plotter.reset_camera(render=False)

    def _fit_scene(self, marks):
        if not marks:
            self.plotter.reset_camera(render=False)
            return
        anchors = np.asarray([mark.position for mark in marks], float)
        low, high = anchors.min(axis=0), anchors.max(axis=0)
        bounds = np.asarray(self.plotter.renderer.ComputeVisiblePropBounds()).reshape(3, 2)
        if np.all(bounds[:, 0] <= bounds[:, 1]):
            low = np.minimum(low, bounds[:, 0])
            high = np.maximum(high, bounds[:, 1])
        self.plotter.reset_camera(bounds=tuple(np.column_stack((low, high)).ravel()), render=False)

    def focus_at(self, point, half_extent=FOCUS_HALF_MM):
        """Fit the camera around a point without replacing any actors."""
        point = np.asarray(point, float)
        low, high = point - half_extent, point + half_extent
        bounds = tuple(np.column_stack((low, high)).ravel())
        self.plotter.reset_camera(bounds=bounds, render=False)
        self.foreground.reset_clipping()


OUTLINE_DASH_MM = 12.0  # World-space dash length on an unmeasured face.


def _dashed_outline(points, closed):
    vertices = np.asarray(points, dtype=float)
    if closed:
        vertices = np.vstack((vertices, vertices[0]))
    starts, ends = vertices[:-1], vertices[1:]
    segments = []
    for start, end in zip(starts, ends):
        count = max(1, int(np.ceil(np.linalg.norm(end - start) / OUTLINE_DASH_MM)))
        fractions = np.arange(count) / count
        direction = end - start
        segments.extend(np.stack((start + fractions[:, None] * direction,
                                  start + (fractions + 0.5 / count)[:, None] * direction), axis=1))
    return line_segments_from_points(np.asarray(segments).reshape(-1, 3))
