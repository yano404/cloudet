"""The new window's 3D view: the old window's VTK view (:func:`cloudet.ui.qt_helpers.make_vtk_view`) showing
scans registered (their display points, read from the display caches off the UI thread) and a focus: points with
labels and lines (a reference point's observations, an overlap's scans). It answers what the reused Reference
points tab asks of the old window's Review (``registered``, ``colour``, ``show_focus``)."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.workers import ComputeWorker

__all__ = ["View3D"]

PREFIX = "n2_"
FOCUS_HALF_MM = 80.0


class View3D(QWidget):
    def __init__(self, win, parent=None):
        super().__init__(parent)
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.caption = QLabel("")
        self.caption.setObjectName("muted")
        lay.addWidget(self.caption)
        self.plotter = None
        try:
            from cloudet.app2.render_visibility import make_embedded_vtk_view, render_while_visible

            self.plotter = make_embedded_vtk_view(self)
            render_while_visible(self.plotter)
            lay.addWidget(self.plotter, 1)
            self.plotter.set_background("white")
        except Exception as e:  # noqa: BLE001 - a window without 3D still works (said)
            lay.addWidget(QLabel(f"3D view not available: {e}"), 1)
        self.colours: dict = {}
        self.overlay_lines: list = []  # polylines over the focus (a face Review's section lines)
        self.on_pick = None  # fn(point) when a picked point of a cloud is clicked (R3: a face chosen in 3D)
        self.points: dict = {}  # scan -> display points (exported frame)
        self.focus: dict | None = None
        self.scans_shown: list = []
        self._jobs = OneAtATime(self._start_read)
        self.worker = None

    # ---------------------------------------------------------------- what the reused tabs ask

    def registered(self) -> dict:
        return dict(self.win.transforms or {})

    def colour(self, sid: str) -> str:
        from cloudet.registration.face_gap import default_colour

        if sid not in self.colours:
            self.colours[sid] = default_colour(sid, [s.id for s in self.win.scans.scans])
        return self.colours[sid]

    def show_focus(self, spec: dict | None) -> None:
        """A focus (the old window's Review's spec: ``scans``, ``points`` [(xyz, colour, label)], ``lines``,
        ``label``; ``clouds`` [(xyz, colour, size)] drawn over the scans, those flagged pickable clicked through
        ``on_pick``), or None: nothing but the caption. The spec's ``on_pick`` (or none) takes a click from now:
        a click never reaches a tab whose display is gone."""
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
                           line_width=4, reset_camera=False, pickable=False)

    def _set_picking(self, p, mode) -> None:
        """How a point is picked: "click" (R3: a click on a coloured face; Compare: on a scan), "key" (P under the
        cursor) or None (no picking)."""
        if getattr(self, "_picking", None) == mode:
            return
        try:
            p.disable_picking()
        except Exception:  # noqa: BLE001 - none enabled yet
            pass
        self._picking = None
        if mode is None:
            return
        try:
            p.enable_point_picking(callback=self.picked, show_message=False, left_clicking=(mode == "click"),
                                   show_point=False)
        except Exception:  # noqa: BLE001 - picking is a convenience (R3's table, Mark's card do the same)
            pass
        self._picking = mode

    def nearest_scan(self, point) -> str | None:
        """The scan shown whose points (as placed now) are nearest ``point`` (a click in 3D), within 50 mm."""
        spec = self.focus or {}
        T = spec.get("transforms") or self.registered()
        best = (50.0, None)
        for sid in self.scans_shown:
            P = self.points.get(sid)
            if P is None or not len(P) or sid not in T:
                continue
            M = np.asarray(T[sid], float)
            Q = P[:: max(1, len(P) // 20000)] @ M[:3, :3].T + M[:3, 3]
            d = float(np.min(np.linalg.norm(Q - point, axis=1)))
            if d < best[0]:
                best = (d, sid)
        return best[1]

    def picked(self, point) -> None:
        """A point of the 3D view picked (clicked): handed to ``on_pick``."""
        if self.on_pick is not None and point is not None:
            self.win.guard(lambda: self.on_pick(np.asarray(point, float)))

    # ---------------------------------------------------------------- drawing

    def show_scans(self, ids: list) -> None:
        own = bool((self.focus or {}).get("own"))  # Mark: a scan in its own frame (registered or not)
        placed = (self.focus or {}).get("transforms") or self.registered()  # Compare: the first solution's placement
        self.scans_shown = [s for s in ids if own or s in placed]
        missing = [s for s in self.scans_shown if s not in self.points]
        if missing:
            self._jobs.request((str(self.win.project_root), tuple(missing)))
        self.redraw()

    def _start_read(self, job) -> None:
        from pathlib import Path

        from cloudet.registration.multiscan import scan_display_xyz

        root, ids = Path(job[0]), job[1]
        v = self.win.settings.view
        by_id = {s.id: s for s in self.win.scans.scans}

        def read():
            out = {}
            for sid in ids:
                xyz = scan_display_xyz(root, by_id[sid], voxel_size=v.display_voxel_size_mm,
                                       max_points=v.display_max_points, backend=v.display_downsample_backend)
                cap = int(v.overlay_max_points)
                if len(xyz) > cap:
                    xyz = xyz[np.sort(np.random.default_rng(0).choice(len(xyz), size=cap, replace=False))]
                out[sid] = xyz
            return out

        self.win.status(f"reading the display points of {', '.join(ids)} …")
        w = ComputeWorker(read, self)
        w.finished.connect(lambda: self._read_done(w, job))
        w.finished.connect(w.deleteLater)
        self.worker = w
        w.start()

    def _read_done(self, w, job) -> None:
        self.worker = None
        wanted = self._jobs.done(job)
        if self.win.closed or str(self.win.project_root) != job[0]:
            return
        if w.error is not None:
            self.win.status(f"display points not read: {w.error}")
            return
        self.points.update(w.result)
        if wanted:
            self.win.status("")
        self.redraw()

    def clear_project(self) -> None:
        self._jobs.cancel()
        self.points, self.colours, self.focus, self.scans_shown = {}, {}, None, []
        self.redraw()

    def redraw(self) -> None:
        spec = self.focus
        self.caption.setText("registered · " + (spec.get("label", "") if spec else
                                                ", ".join(self.scans_shown) or "select a row to see it here"))
        p = self.plotter
        if p is None:
            return
        for name in [n for n in p.actors if str(n).startswith(PREFIX)]:
            p.remove_actor(name, render=False)
        T = (spec or {}).get("transforms") or self.registered()
        own = bool((spec or {}).get("own"))
        grey, chosen = (spec or {}).get("scan_colour"), (spec or {}).get("highlight")
        pick = (spec or {}).get("pick")
        for sid in self.scans_shown:
            P = self.points.get(sid)
            if P is None or not len(P) or (not own and sid not in T):
                continue
            M = np.eye(4) if own else np.asarray(T[sid], float)
            colour = self.colour(sid) if grey is None or sid == chosen else grey
            p.add_points(P @ M[:3, :3].T + M[:3, 3], name=f"{PREFIX}scan_{sid}", color=colour,
                         point_size=3 if sid == chosen else 2,
                         opacity=1.0 if sid == chosen and grey else float((spec or {}).get("scan_opacity", 0.5)),
                         reset_camera=False, pickable=pick in ("key", "click"))
        self._set_picking(p, "key" if pick == "key" else
                          ("click" if (spec or {}).get("clouds") or pick == "click" else None))
        for k, (xyz, colour, size) in enumerate((spec or {}).get("clouds", [])):  # e.g. an ICP's points, per face
            p.add_points(np.asarray(xyz, float), name=f"{PREFIX}cloud{k}", color=colour, point_size=size,
                         reset_camera=False, pickable=True)

        if spec:
            pts = spec.get("points", [])
            symbols = spec.get("point_symbols")
            if symbols:
                from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D
                from pyvista import Color

                for k, ((x, colour, label), symbol) in enumerate(zip(pts, symbols)):
                    actor = vtkBillboardTextActor3D()
                    actor.SetPosition(*x)
                    actor.SetInput(("×" if symbol == "cross" else "○") + " " + label)
                    style = actor.GetTextProperty()
                    style.SetFontSize(15)
                    style.SetBold(True)
                    style.SetColor(*Color(colour).float_rgb)
                    p.add_actor(actor, name=f"{PREFIX}pt{k}", pickable=False, reset_camera=False, render=False)
            else:
                for k, (x, colour, _label) in enumerate(pts):
                    p.add_points(np.asarray(x, float)[None], name=f"{PREFIX}pt{k}", color=colour, point_size=22,
                                 render_points_as_spheres=True, reset_camera=False, pickable=bool(spec.get("pick_points")))
                if pts:
                    p.add_point_labels(np.array([x for x, _c, _l in pts], float), [l for _x, _c, l in pts],
                                       name=f"{PREFIX}labels", font_size=11, point_size=1, shape_opacity=0.6,
                                       always_visible=True, reset_camera=False)
            import pyvista as pv

            for k, arrow in enumerate(spec.get("arrows", [])):  # Compare: each scan's difference, enlarged
                a, b, colour = arrow[:3]
                width = float(arrow[3]) if len(arrow) > 3 else 1.0  # thicker for the scan chosen
                v = np.asarray(b, float) - np.asarray(a, float)
                if np.linalg.norm(v) > 0:
                    p.add_mesh(pv.Arrow(start=np.asarray(a, float), direction=v, scale=float(np.linalg.norm(v)),
                                        tip_length=0.2, shaft_radius=0.02 * width, tip_radius=0.06 * width),
                               name=f"{PREFIX}arrow{k}", color=colour, reset_camera=False, pickable=False)
            for k, (P, colour, width) in enumerate(spec.get("polylines", [])):  # Compare: rotation axes and arcs
                P = np.asarray(P, float)
                if len(P) >= 2:
                    p.add_mesh(pv.lines_from_points(P), name=f"{PREFIX}poly{k}", color=colour, line_width=width,
                               reset_camera=False, pickable=False)
            for k, (a, b) in enumerate(spec.get("lines", [])):
                p.add_mesh(pv.Line(np.asarray(a, float), np.asarray(b, float)), name=f"{PREFIX}line{k}", color="black",
                           line_width=3, reset_camera=False, pickable=False)
            if spec.get("focus_point") is not None:  # Mark: a sticker chosen, the camera to it
                c = np.asarray(spec["focus_point"], float)
                lo, hi = c - FOCUS_HALF_MM, c + FOCUS_HALF_MM
                p.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
            elif pts and spec.get("fit") == "points" and not spec.get("keep_camera"):
                c = np.mean([np.asarray(x, float) for x, _c, _l in pts], axis=0)
                lo, hi = c - FOCUS_HALF_MM, c + FOCUS_HALF_MM
                p.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
            elif (self.scans_shown or spec.get("fit") == "all") and not spec.get("keep_camera"):
                p.reset_camera()
        self._draw_overlay(p)  # the section lines, kept over every redraw
        p.render()
