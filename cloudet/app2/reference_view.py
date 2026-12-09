"""The new window's 3D view: the old window's VTK view (:func:`cloudet.gui.common.qt_helpers.make_vtk_view`) showing
scans registered (their display points, read from the display caches off the UI thread) and a focus: points with
labels and lines (a reference point's observations, an overlap's scans). It answers what the reused Reference
points tab asks of the old window's Review (``registered``, ``colour``, ``show_focus``)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.core.se3 import transform_rows
from cloudet.register.constants import FOCUS_HALF_MM
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.workers import ComputeWorker

__all__ = ["View3D"]

PREFIX = "n2_"
AXES_SIZE = 120


class View3D(QWidget):
    def __init__(self, win, parent=None):
        super().__init__(parent)
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        lay.addWidget(self.caption)
        self.plotter = None
        self.axes = None
        self._foreground = None
        self._front_actors = {}
        try:
            from cloudet.gui.common.render_surface import make_embedded_vtk_view, render_while_visible

            self.plotter = make_embedded_vtk_view(self)
            render_while_visible(self.plotter)
            lay.addWidget(self.plotter, 1)
            self.plotter.set_background("white")
            self.axes = self.plotter.add_axes(interactive=False, label_size=(0.32, 0.14))
            self._size_axes(self.plotter.size())
            window = self.plotter.ren_win
            for renderer in window.GetRenderers():
                if renderer.HasViewProp(self.axes):
                    # Keep the orientation widget above the screen-space and 3D marks.
                    window.SetNumberOfLayers(max(3, window.GetNumberOfLayers()))
                    renderer.SetLayer(2)
                    break
            self.plotter.installEventFilter(self)
        except Exception as e:  # noqa: BLE001 - a window without 3D still works (said)
            lay.addWidget(QLabel(f"3D view not available: {e}"), 1)
        self.colours: dict = {}
        self.overlay_lines: list = []  # polylines over the focus (a face Review's section lines)
        self.on_pick = None
        self._press = None
        self.points: dict = {}  # scan -> display points (exported frame)
        self.focus: dict | None = None
        self._jobs = OneAtATime(self._start_read)
        self.worker = None

    # ---------------------------------------------------------------- what the reused tabs ask

    def registered(self) -> dict:
        return dict(self.win.transforms or {})

    def colour(self, sid: str) -> str:
        from cloudet.register.face_gap import default_colour

        if sid not in self.colours:
            self.colours[sid] = default_colour(sid, [s.id for s in self.win.scans.scans])
        return self.colours[sid]

    def show_focus(self, spec: dict | None) -> None:
        """A focus (the old window's Review's spec: ``scans``, ``points`` [(xyz, colour, label)], ``lines``,
        ``label``; ``clouds`` [(xyz, colour, size)] drawn over the scans), or None. If ``on_pick`` is set, only
        ``click_marks`` can be selected, and a click never reaches a tab whose display is gone."""
        self._press = None
        self.focus = spec
        self.on_pick = (spec or {}).get("on_pick")
        self.overlay_lines = []
        self.show_scans([] if spec is None else list(spec.get("scans", [])))

    def set_overlay_lines(self, lines) -> None:
        """Polylines drawn over the focus (a face Review's two section lines), the camera kept."""
        self.overlay_lines = [np.asarray(x, float) for x in lines]
        p = self.plotter
        if p is None:
            return
        self._draw_overlay(p)
        p.render()

    def _draw_overlay(self, p) -> None:
        import pyvista as pv

        for name in [n for n in p.actors if str(n).startswith(PREFIX + "ovl")]:
            p.remove_actor(name, render=False)
        for k, P in enumerate(self.overlay_lines):
            if len(P) >= 2:
                p.add_mesh(pv.lines_from_points(P), name=f"{PREFIX}ovl{k}", color=("#111111", "#7c3aed")[k % 2],
                           line_width=4, reset_camera=False, pickable=False, render=False)

    def _put_in_front(self, name, actor):
        """Render selection marks after the clouds, using the same camera and a clean depth buffer."""
        if self._foreground is None:
            from vtkmodules.vtkRenderingCore import vtkRenderer

            self._foreground = vtkRenderer()
            self._foreground.SetLayer(1)
            self._foreground.InteractiveOff()
            self._foreground.SetPreserveDepthBuffer(False)
            window = self.plotter.ren_win
            window.SetNumberOfLayers(max(2, window.GetNumberOfLayers()))
            window.AddRenderer(self._foreground)
        self._foreground.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        self.plotter.renderer.RemoveViewProp(actor)
        self._foreground.AddViewProp(actor)
        self._front_actors[name] = actor

    def _remove_actor(self, name):
        actor = self._front_actors.pop(name, None)
        if actor is not None:
            self._foreground.RemoveViewProp(actor)
        else:
            self.plotter.remove_actor(name, render=False)

    def _labelled_mark(self, name, point, colour, label, symbol, radius):
        """Anchor a screen-sized glyph and an offset label at one world position."""
        from pyvista import Color, PolyData, lines_from_points
        from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D

        def put(shape, actor_name, rgb, width):
            mapper = vtkPolyDataMapper2D()
            mapper.SetInputData(shape)
            glyph = vtkActor2D()
            glyph.SetMapper(mapper)
            anchor = glyph.GetPositionCoordinate()
            anchor.SetCoordinateSystemToWorld()
            anchor.SetValue(*point)
            glyph.GetProperty().SetColor(*rgb)
            glyph.GetProperty().SetLineWidth(width)
            glyph.PickableOff()
            self._put_in_front(actor_name, glyph)

        white = (1., 1., 1.)
        rgb = Color(colour).float_rgb
        width = 3 if radius >= 7 else 2
        if symbol == "cross":
            path = radius * np.array([[-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.], [1., -1., 0.]])
            shape = PolyData(path, lines=[2, 0, 1, 2, 2, 3])
            put(shape, f"{name}-outline", white, width + 3)
        else:
            angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            unit = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
            face = [len(unit), *range(len(unit))]
            put(PolyData((radius + width / 2 + 1) * unit, faces=face), f"{name}-outline", white, 1)
            shape = (PolyData(radius * unit, faces=face) if symbol == "filled_circle"
                     else lines_from_points(radius * unit, close=True))
        put(shape, name, rgb, width)
        self._point_label(f"{name}-label", point, label, (int(radius) + 3, int(radius) // 2))

    def _point_label(self, name, point, label, offset, colour=None):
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
        self._put_in_front(name, text)

    def _size_axes(self, size):
        if self.axes is not None and size.width() > 0 and size.height() > 0:
            side = min(AXES_SIZE, size.width(), size.height())
            self.plotter.renderer.axes_widget.SetViewport(0, 0, side / size.width(), side / size.height())

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if watched is self.plotter:
            kind = event.type()
            if kind == QEvent.Resize:
                self._size_axes(event.size())
            elif kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
                self._press = (event.position(), self.focus) if event.button() == Qt.LeftButton and self.on_pick else None
            elif kind == QEvent.MouseMove and self._press is not None:
                if (event.position() - self._press[0]).manhattanLength() > 4:
                    self._press = None
            elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                press, self._press = self._press, None
                if press is not None and (event.position() - press[0]).manhattanLength() <= 4:
                    xy = event.position()
                    focus = press[1]
                    QTimer.singleShot(0, self, lambda: self._click(xy, focus))
        # VTK still gets every mouse event, including the release of a drag.
        return super().eventFilter(watched, event)

    def _click(self, xy, focus):
        if self.focus is not focus or self.on_pick is None or self.win.closed:
            return
        renderer = self.plotter.renderer
        vtk_matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        matrix = np.array([[vtk_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        key = self._near_mark(focus.get("click_marks", ()), matrix, (self.plotter.width(), self.plotter.height()),
                              (xy.x(), xy.y()))
        if key is not None:
            self.win.guard(lambda: self.on_pick(key))

    @staticmethod
    def _near_mark(marks, matrix, size, xy):
        """Find a projected mark within ten Qt pixels, including the segments of an arrow or arc."""
        best, key = (100.0, float("inf")), None
        for identifier, points, connected in marks:
            pts = np.asarray(points, float).reshape(-1, 3)
            if not len(pts):
                continue
            clip = pts @ matrix[:, :3].T + matrix[:, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                ndc = clip[:, :3] / clip[:, 3, None]
            valid = (clip[:, 3] > 0) & (np.abs(ndc[:, 2]) <= 1)
            xy_on_view = (ndc[:, :2] * [1, -1] + 1) * (np.asarray(size) / 2)
            delta = xy_on_view - xy
            distances = np.where(valid, np.sum(delta ** 2, axis=1), np.inf)
            depth = ndc[:, 2]
            if connected and len(pts) > 1:
                d = np.diff(xy_on_view, axis=0)
                denom = np.sum(d * d, axis=1)
                numer = -np.sum(delta[:-1] * d, axis=1)
                u = np.clip(np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0), 0, 1)
                near = np.sum((delta[:-1] + u[:, None] * d) ** 2, axis=1)
                distances = np.concatenate((distances, np.where(valid[:-1] & valid[1:], near, np.inf)))
                depth = np.concatenate((depth, depth[:-1] + u * np.diff(depth)))
            i = int(np.argmin(distances))
            score = (distances[i], depth[i])
            if score < best:
                best, key = score, identifier
        return key

    def restyle(self, spec):
        """Restyle marks and existing point actors without uploading a cloud or resetting the camera."""
        self._press = None
        previous, self.focus = self.focus, spec
        self.on_pick = spec.get("on_pick")
        self.redraw(reuse_clouds=True, previous=previous)

    # ---------------------------------------------------------------- drawing

    @property
    def scans_shown(self):
        return self.win.project_state.view.visible_scans

    def show_scans(self, ids: list) -> None:
        """Show the selected scans for which this view has a placement."""
        own = bool((self.focus or {}).get("own"))  # Mark: a scan in its own frame (registered or not)
        placed = (self.focus or {}).get("transforms") or self.registered()  # Compare: the first solution's placement
        self.win.project_state.update(visible_scans=tuple(scan for scan in ids if own or scan in placed))
        missing = [s for s in self.scans_shown if s not in self.points]
        if missing:
            settings = self.win.settings.view
            request = self.win.project_state.request("display", tuple(missing), (settings,))
            self._jobs.request((self.win.project_root, tuple(missing), settings, request))
        else:
            self._jobs.cancel()
        self.redraw()

    def _start_read(self, job) -> None:
        from cloudet.data.scan_projects import scan_display_xyz

        root, ids, v, _request = job
        by_id = {s.id: s for s in self.win.scans.scans}
        cache = not getattr(self.win, 'read_only', False)

        def read():
            out = {}
            for sid in ids:
                xyz = scan_display_xyz(root, by_id[sid], voxel_size=v.display_voxel_size_mm,
                                       max_points=v.display_max_points, backend=v.display_downsample_backend, cache=cache)
                cap = int(v.overlay_max_points)
                if len(xyz) > cap:
                    xyz = xyz[np.sort(np.random.default_rng(0).choice(len(xyz), size=cap, replace=False))]
                out[sid] = xyz
            return out

        self.win.status(f"Reading display points for {len(ids)} scans …")
        w = ComputeWorker(read, self)
        w.finished.connect(lambda: self._read_done(w, job))
        w.finished.connect(w.deleteLater)
        self.worker = w
        w.start()

    def _read_done(self, w, job) -> None:
        self.worker = None
        wanted = self._jobs.done(job)
        if (not wanted or self.win.closed or self.win.settings.view != job[2]
                or not self.win.project_state.accepts(job[3])):
            return
        if w.error is not None:
            self.win.status(f"display points not read: {w.error}")
            return
        self.points.update(w.result)
        self.win.status_now("Drawing the display points …")
        self.redraw()
        self.win.status((self.focus or {}).get("display_result", f"Display points ready · {len(self.scans_shown)} scans"))

    def clear_project(self) -> None:
        self._jobs.cancel()
        self.points, self.colours, self.focus = {}, {}, None
        self.win.project_state.update(visible_scans=())
        self.on_pick = self._press = None
        self.redraw()

    def redraw(self, *, reuse_clouds=False, previous=None) -> None:
        spec = self.focus
        label = spec.get("label", "") if spec else ", ".join(self.scans_shown) or "select a row to see it here"
        self.caption.setText(label if (spec or {}).get("comparison") else f"registered · {label}")
        p = self.plotter
        if p is None:
            return
        from pyvista import Color

        options = spec or {}
        front = options.get("front_marks", False)
        front_clouds = options.get("front_clouds", ())
        same_moves = (previous is not None and options.get("comparison_moves") is not None
                      and options["comparison_moves"] is previous.get("comparison_moves"))
        keep = (PREFIX + "scan_", PREFIX + "cloud", PREFIX + "pt", PREFIX + "labels")
        if same_moves:
            keep += (PREFIX + "arrow", PREFIX + "poly", PREFIX + "tip")
        for name in [*p.actors, *self._front_actors]:
            if str(name).startswith(PREFIX) and not (reuse_clouds and str(name).startswith(keep)):
                self._remove_actor(name)

        def restyle(name, colour, size, opacity=None):
            if not reuse_clouds:
                return False
            actor = self._front_actors.get(name)
            if actor is None:
                actor = p.actors.get(name)
            if actor is None:
                return False
            prop = actor.GetProperty()
            prop.SetColor(*Color(colour).float_rgb)
            prop.SetPointSize(size)
            if opacity is not None:
                prop.SetOpacity(opacity)
            return True
        T = (spec or {}).get("transforms") or self.registered()
        own = bool((spec or {}).get("own"))
        grey, chosen = (spec or {}).get("scan_colour"), (spec or {}).get("highlight")
        stride = (spec or {}).get("scan_stride", 1)
        for sid in self.scans_shown:
            P = self.points.get(sid)
            if P is None or not len(P) or (not own and sid not in T):
                continue
            M = np.eye(4) if own else np.asarray(T[sid], float)
            colour = (options.get("selected_scan_colour") or self.colour(sid)) if sid == chosen else (
                self.colour(sid) if grey is None else grey)
            name, size = f"{PREFIX}scan_{sid}", 3 if sid == chosen else 2
            opacity = float((spec or {}).get("scan_opacity", 0.5))
            if not restyle(name, colour, size, opacity):
                p.add_points(transform_rows(M, P[::stride]), name=name, color=colour, point_size=size,
                             opacity=opacity, reset_camera=False, pickable=False, render=False)
        for k, (xyz, colour, size) in enumerate((spec or {}).get("clouds", [])):
            name = f"{PREFIX}cloud{k}"
            if not restyle(name, colour, size):
                actor = p.add_points(np.asarray(xyz, float), name=name, color=colour, point_size=size,
                                     reset_camera=False, pickable=False, render=False)
                if k in front_clouds:
                    self._put_in_front(name, actor)

        if spec:
            pts = spec.get("points", [])
            symbols = spec.get("point_symbols")
            if symbols:
                for k, ((x, colour, label), symbol) in enumerate(zip(pts, symbols)):
                    name = f"{PREFIX}pt{k}"
                    radius = spec.get("point_sizes", {}).get(k, 4)
                    if previous is not None and name in self._front_actors:
                        if (previous["points"][k][1:] == (colour, label)
                                and previous.get("point_sizes", {}).get(k, 4) == radius):
                            continue
                        self._remove_actor(name)
                        self._remove_actor(f"{name}-outline")
                        self._remove_actor(f"{name}-label")
                    self._labelled_mark(name, x, colour, label, symbol, radius)
            else:
                for k, (x, colour, label) in enumerate(pts):
                    name = f"{PREFIX}pt{k}"
                    size = spec.get("point_sizes", {}).get(k, 22)
                    if not restyle(name, colour, size):
                        actor = p.add_points(np.asarray(x, float)[None], name=name, color=colour, point_size=size,
                                             render_points_as_spheres=True, reset_camera=False, pickable=False,
                                             render=False)
                        if front:
                            self._put_in_front(name, actor)
                    if options.get("comparison"):
                        label_name = f"{name}-label"
                        rgb = Color(colour).float_rgb
                        if label_name in self._front_actors:
                            self._front_actors[label_name].GetTextProperty().SetColor(*rgb)
                        else:
                            self._point_label(label_name, x, label, (6, 5), colour=rgb)
                if pts and not reuse_clouds and not options.get("comparison"):
                    actor = p.add_point_labels(np.array([x for x, _c, _l in pts], float), [l for _x, _c, l in pts],
                                               name=f"{PREFIX}labels", font_size=11, shape_opacity=0.6,
                                               always_visible=True, show_points=False, reset_camera=False,
                                               render=False)
                    if front:
                        self._put_in_front(f"{PREFIX}labels-labels", actor)
            import pyvista as pv

            for k, arrow in enumerate(spec.get("arrows", [])):  # Compare: each scan's difference, enlarged
                a, b, colour = arrow[:3]
                width = float(arrow[3]) if len(arrow) > 3 else 1.0  # thicker for the scan chosen
                name = f"{PREFIX}arrow{k}"
                if same_moves:
                    if arrow[2:] == previous["arrows"][k][2:]:
                        continue
                    self._remove_actor(name)
                v = np.asarray(b, float) - np.asarray(a, float)
                if np.linalg.norm(v) > 0:
                    actor = p.add_mesh(pv.Arrow(start=np.asarray(a, float), direction=v, scale=float(np.linalg.norm(v)),
                                                tip_length=0.2, shaft_radius=0.02 * width, tip_radius=0.06 * width),
                                       name=name, color=colour, reset_camera=False, pickable=False, render=False)
                    self._put_in_front(name, actor)
            for k, (P, colour, width) in enumerate(spec.get("polylines", [])):  # Compare: rotation axes and arcs
                name = f"{PREFIX}poly{k}"
                if same_moves and name in self._front_actors:
                    prop = self._front_actors[name].GetProperty()
                    prop.SetLineWidth(width)
                    prop.SetColor(*Color(colour).float_rgb)
                    continue
                P = np.asarray(P, float)
                if len(P) >= 2:
                    actor = p.add_mesh(pv.lines_from_points(P), name=name, color=colour, line_width=width,
                                       reset_camera=False, pickable=False, render=False)
                    self._put_in_front(name, actor)
            for k, (vertices, colour, selected) in enumerate(spec.get("arrowheads", [])):
                name = f"{PREFIX}tip{k}"
                if same_moves and previous["arrowheads"][k][1:] == (colour, selected):
                    continue
                self._remove_actor(name)
                # Draw the planar outline rather than a second 3D arrow.
                actor = p.add_mesh(pv.lines_from_points(vertices, close=True), name=name, color=colour,
                                   line_width=2.5 if selected else 1.25, lighting=False,
                                   reset_camera=False, pickable=False, render=False)
                self._put_in_front(name, actor)
            for k, (a, b) in enumerate(spec.get("lines", [])):
                p.add_mesh(pv.Line(np.asarray(a, float), np.asarray(b, float)), name=f"{PREFIX}line{k}", color="black",
                           line_width=3, reset_camera=False, pickable=False, render=False)
            if reuse_clouds:
                pass
            elif spec.get("focus_point") is not None:  # Mark: a sticker chosen, the camera to it
                c = np.asarray(spec["focus_point"], float)
                lo, hi = c - FOCUS_HALF_MM, c + FOCUS_HALF_MM
                p.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), render=False)
            elif pts and spec.get("fit") == "points" and not spec.get("keep_camera"):
                c = np.mean([np.asarray(x, float) for x, _c, _l in pts], axis=0)
                lo, hi = c - FOCUS_HALF_MM, c + FOCUS_HALF_MM
                p.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), render=False)
            elif (self.scans_shown or spec.get("fit") == "all") and not spec.get("keep_camera"):
                p.reset_camera(render=False)
        if not reuse_clouds and self._front_actors:
            bounds = np.asarray([p.renderer.ComputeVisiblePropBounds(), self._foreground.ComputeVisiblePropBounds()])
            bounds = bounds[np.all(bounds[:, ::2] <= bounds[:, 1::2], axis=1)]
            if len(bounds):
                limits = np.column_stack((bounds[:, ::2].min(axis=0), bounds[:, 1::2].max(axis=0)))
                p.renderer.ResetCameraClippingRange(*limits.ravel())
        self._draw_overlay(p)  # the section lines, kept over every redraw
        p.render()
