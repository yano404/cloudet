"""Measure: the faces of several scans at once, named (the Faces dock; measure/faces.json).

Measure refers to the planes fitted in Mark (Register's groups) and to its own groups for faces Mark
has not fitted (:mod:`cloudet.registration.named_faces`). The dock

* shows the chosen scans in the registered frame (the scan list's overlays: on/off and colour per
  scan) and, over them, every plane of those scans as its inlier points (the points the plane was
  fitted to; a named face in its name's colour, other planes in their scan's; the clouds grey);
* selects a plane from a pick on any shown scan (the nearest inlier point: its scan and plane), names
  it or adds it to a name (Measure's own pick-and-fit works as before while this is off);
* lists the names: per plane its scan, group, points, inlier fraction, mad, status and whether it was
  refitted (or removed) since it was named; per pair of planes of one name their difference, angle,
  predicted 1σ and ratio (over 3 marked); for two selected names their distance and angle with 1σ
  split as Reduce does;
* lists candidates of one face across scans (``suggest_face_merges``): nothing is named until a person
  adds them.

Planes are read off the UI thread, only for the scans shown, and again only for a scan whose group
files changed. The layer is drawn by the window's view listener (:meth:`sync_layer`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError
from cloudet.ui.widgets import UI_STYLE, _make_collapsible_card

LAYER_ACTOR = "faces_layer"
NAME_COLOURS = ("#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c",
                "#008080", "#9a6324", "#800000", "#808000", "#000075")
SCAN_COLOURS = ("own", "grey")
MAX_LAYER_POINTS = 20_000  # per plane, drawn


def _rgb(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)


def _group_signature(root: Path, scan: str) -> tuple:
    """The scan's group files in both phases (names, sizes, mtimes): what its planes are read from."""
    from cloudet.project.osfiles import glob_files
    from cloudet.registration.multiscan import phase_dir

    sig = []
    for ph in ("register", "measure"):
        d = phase_dir(root, scan, ph) / "groups"
        if d.is_dir():
            for f in sorted(glob_files(d, "group_*.json")):  # OS files (._*) left out
                st = f.stat()
                sig.append((ph, f.name, st.st_size, st.st_mtime_ns))
    return tuple(sig)


class FacesPanel:
    """The Faces dock (Measure workspace)."""

    scan_table = None
    layer_cb = None
    grey_cb = None
    select_btn = None
    selected_label = None
    name_combo = None
    tree = None
    relation_label = None
    warn_label = None
    suggest_table = None
    overlap_cb = None

    def __init__(self, win):
        self.win = win
        self.faces = None  # NamedFaces as on disk (or as last saved here)
        self.planes: dict = {}  # (scan, phase, group, plane_index) -> (FacePlane, quality with points)
        self._signatures: dict = {}  # scan -> group files signature the planes were read for
        self.selected: tuple | None = None  # the plane picked
        self.suggestions: list = []
        self._layer_key = None
        self._layer_index: np.ndarray | None = None  # per drawn point: index into self._layer_keys
        self._layer_keys: list = []
        self._layer_points: np.ndarray | None = None  # view frame

    # ------------------------------------------------------------------ dock

    def build_dock(self) -> None:
        dock = QDockWidget("Faces", self.win)
        dock.setObjectName("dockFaces")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        title = QLabel("FACES")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        self._build_scans_card(lay)
        self._build_select_card(lay)
        self._build_names_card(lay)
        self._build_suggest_card(lay)
        self.warn_label = QLabel("")
        self.warn_label.setWordWrap(True)
        self.warn_label.setStyleSheet("color: #b45309;")
        self.warn_label.setVisible(False)
        lay.addWidget(self.warn_label)
        lay.addStretch(1)
        from PySide6.QtWidgets import QFrame, QScrollArea

        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        dock.setWidget(scroll)
        dock.setMinimumWidth(360)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.faces_dock = dock
        if self.win.measure_dock is not None:
            self.win.tabifyDockWidget(self.win.measure_dock, dock)
        dock.setVisible(False)

    def _build_scans_card(self, lay) -> None:
        card, body = _make_collapsible_card("SCANS (registered frame)", expanded=True)
        self.scan_table = QTableWidget(0, 3)
        self.scan_table.setHorizontalHeaderLabels(["scan", "show", "colour"])
        self.scan_table.verticalHeader().setVisible(False)
        self.scan_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.scan_table.setMinimumHeight(140)
        body.addWidget(self.scan_table)
        row = QHBoxLayout()
        self.layer_cb = QCheckBox("Planes as their inliers")
        self.layer_cb.setChecked(True)
        self.layer_cb.setToolTip("Each plane of the shown scans drawn as the points it was fitted to "
                                 "(a named face in its name's colour); the rest of the cloud stays as the scan shows it")
        self.layer_cb.toggled.connect(lambda _=False: self.win._view_inputs_changed())
        row.addWidget(self.layer_cb)
        self.grey_cb = QCheckBox("Clouds grey")
        self.grey_cb.setToolTip("The shown scans' clouds in grey: the points no plane uses are grey")
        self.grey_cb.toggled.connect(lambda on: self.win._guard(lambda: self._set_grey(on), busy=False))
        row.addWidget(self.grey_cb)
        body.addLayout(row)
        refresh = QPushButton("Refresh planes")
        refresh.setObjectName("secondaryBtn")
        refresh.setToolTip("Read the shown scans' planes again where their groups changed (Mark refits)")
        refresh.clicked.connect(lambda: self.win._guard(self.refresh))
        body.addWidget(refresh)
        lay.addWidget(card)

    def _build_select_card(self, lay) -> None:
        card, body = _make_collapsible_card("SELECT AND NAME", expanded=True)
        self.select_btn = QPushButton("Select a plane by pick")
        self.select_btn.setCheckable(True)
        self.select_btn.setToolTip("While on, a pick on any shown scan selects the plane there (its scan and "
                                   "plane) instead of fitting a new one")
        body.addWidget(self.select_btn)
        self.selected_label = QLabel("no plane selected")
        self.selected_label.setWordWrap(True)
        body.addWidget(self.selected_label)
        row = QHBoxLayout()
        self.name_combo = QComboBox()
        self.name_combo.setEditable(True)
        self.name_combo.setToolTip("A new name, or one of the names to add the plane to")
        row.addWidget(self.name_combo, 1)
        add = QPushButton("Add to name")
        add.setObjectName("primaryBtn")
        add.clicked.connect(lambda: self.win._guard(self.add_selected, busy=False))
        row.addWidget(add)
        remove = QPushButton("Remove")
        remove.setObjectName("secondaryBtn")
        remove.setToolTip("Remove the plane selected in the list below from its name")
        remove.clicked.connect(lambda: self.win._guard(self.remove_selected_member, busy=False))
        row.addWidget(remove)
        body.addLayout(row)
        lay.addWidget(card)

    def _build_names_card(self, lay) -> None:
        card, body = _make_collapsible_card("NAMES", expanded=True)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(6)
        self.tree.setHeaderLabels(["name / plane", "points", "inliers", "mad µm", "status", "Δ µm / σ / ratio"])
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.tree.itemSelectionChanged.connect(lambda: self.win._guard(self._on_tree_selection, busy=False))
        self.tree.setMinimumHeight(200)
        body.addWidget(self.tree)
        self.relation_label = QLabel("select two names for their distance and angle")
        self.relation_label.setObjectName("muted")
        self.relation_label.setWordWrap(True)
        body.addWidget(self.relation_label)
        lay.addWidget(card)

    def _build_suggest_card(self, lay) -> None:
        card, body = _make_collapsible_card("CANDIDATES (one face across scans)", expanded=False)
        row = QHBoxLayout()
        btn = QPushButton("Find candidates")
        btn.setObjectName("secondaryBtn")
        btn.clicked.connect(lambda: self.win._guard(self.suggest))
        row.addWidget(btn)
        self.overlap_cb = QCheckBox("also where the scans do not overlap")
        self.overlap_cb.setToolTip("One plane seen in places that do not overlap (normals within 0.5°, 1 mm)")
        row.addWidget(self.overlap_cb)
        body.addLayout(row)
        self.suggest_table = QTableWidget(0, 7)
        self.suggest_table.setHorizontalHeaderLabels(["plane A", "plane B", "angle °", "Δ µm", "apart mm",
                                                      "overlap", "ratio"])
        self.suggest_table.verticalHeader().setVisible(False)
        self.suggest_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.suggest_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.suggest_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.suggest_table.setMinimumHeight(140)
        body.addWidget(self.suggest_table)
        add = QPushButton("Add both to the name above")
        add.setObjectName("secondaryBtn")
        add.setToolTip("A person checks a candidate first: nothing is named automatically")
        add.clicked.connect(lambda: self.win._guard(self.add_suggestion, busy=False))
        body.addWidget(add)
        lay.addWidget(card)

    # ------------------------------------------------------------------ project

    def _root(self) -> Path:
        if self.win._ms_root is None:
            raise UserError("open a multi-scan project first")
        return Path(self.win._ms_root)

    def sync_project(self) -> None:
        """A project opened or changed: its scans, its names; the planes are read when shown."""
        from cloudet.registration.named_faces import NamedFaces, load_faces

        if self.scan_table is None:
            return
        self.planes, self._signatures, self.selected, self.suggestions = {}, {}, None, []
        try:
            self.faces = load_faces(self.win._ms_root) if self.win._ms_root is not None else NamedFaces()
        except ValueError as e:
            self.faces = NamedFaces()
            self._warn([f"measure/faces.json cannot be read: {e}"])
        self.fill_scans()
        self.fill_names()
        self.win._view_inputs_changed()

    def fill_scans(self) -> None:
        t = self.scan_table
        ids = self.win.scans_panel.project_scan_ids() if self.win._ms_root is not None else []
        t.blockSignals(True)
        t.setRowCount(len(ids))
        for i, sid in enumerate(ids):
            t.setItem(i, 0, QTableWidgetItem(sid))
            cb = QCheckBox()
            cb.setChecked(sid == self.win._ms_current or self.win.scans_panel.overlay_shown(sid))
            cb.setEnabled(sid != self.win._ms_current)
            cb.toggled.connect(lambda on, s=sid: self.win._guard(lambda: self.show_scan(s, on)))
            t.setCellWidget(i, 1, cb)
            combo = QComboBox()
            combo.addItems(list(SCAN_COLOURS))
            combo.currentTextChanged.connect(lambda c, s=sid: self.win._guard(lambda: self._set_scan_colour(s, c),
                                                                             busy=False))
            t.setCellWidget(i, 2, combo)
        t.blockSignals(False)

    def shown_scans(self) -> list[str]:
        ids = self.win.scans_panel.project_scan_ids() if self.win._ms_root is not None else []
        return [s for s in ids if s == self.win._ms_current or self.win.scans_panel.overlay_shown(s)]

    # ------------------------------------------------------------------ actions

    def show_scan(self, sid: str, on: bool) -> None:
        if on:
            self.win.scans_panel.preload_overlay(sid)  # off the UI thread; the window keeps painting
        self.win.scans_panel.set_overlay(sid, on)
        self.fill_scans()  # the checkboxes say what is shown
        if on:
            self.refresh()
        else:
            self.win._view_inputs_changed()

    def _set_scan_colour(self, sid: str, choice: str) -> None:
        self.win.scans_panel.set_scan_colour(sid, "#bdbdbd" if choice == "grey" else None)

    def _set_grey(self, on: bool) -> None:
        for sid in self.win.scans_panel.project_scan_ids():
            self.win.scans_panel.set_scan_colour(sid, "#bdbdbd" if on else None)

    def refresh(self) -> None:
        """Read the planes of the shown scans whose group files changed (off the UI thread), check the
        names against them, and redraw."""
        from cloudet.registration.named_faces import current_planes

        root = self._root()
        shown = self.shown_scans()
        stale = [s for s in shown if self._signatures.get(s) != _group_signature(root, s)]
        if stale:
            self.win._status(f"reading the planes of {', '.join(stale)} ...")
            got = self.win._compute_with_pump(lambda: current_planes(root, scans=set(stale), with_points=True))
            self.planes = {k: v for k, v in self.planes.items() if k[0] not in stale}
            self.planes.update(got)
            for s in stale:
                self._signatures[s] = _group_signature(root, s)
        self.fill_names()
        self.win._view_inputs_changed()

    def pick_at(self, world_view: np.ndarray) -> None:
        """Select the plane whose drawn inlier point is nearest the pick (within 5 mm)."""
        if self._layer_points is None or not len(self._layer_points):
            raise UserError("no planes shown: show a scan and its planes first")
        d = np.linalg.norm(self._layer_points - np.asarray(world_view, dtype=np.float64), axis=1)
        k = int(np.argmin(d))
        if d[k] > 5.0:
            raise UserError(f"no plane within 5 mm of the pick (nearest {d[k]:.1f} mm)")
        self.select(self._layer_keys[int(self._layer_index[k])])

    def select(self, key: tuple) -> None:
        if key not in self.planes:
            raise UserError(f"{key} is not a plane of the shown scans")
        self.selected = key
        q = self.planes[key][1]
        name = self.faces.name_of(key) if self.faces is not None else None
        scan, phase, group, pi = key
        self.selected_label.setText(f"{scan} / {group} / p{pi} ({'Mark' if phase == 'register' else 'Measure'}): "
                                    f"{q['n_points']:,} points, mad {q['mad_um']:.0f} µm {q['status']}"
                                    + (f" — in {name!r}" if name else ""))
        if name:
            self.name_combo.setCurrentText(name)
        self.win._status(f"selected {scan}/{group}/p{pi}")

    def add_selected(self) -> None:
        if self.selected is None:
            raise UserError("select a plane first (pick it with 'Select a plane by pick' on)")
        self._add(self.name_combo.currentText(), [self.selected])

    def _add(self, name: str, keys: list) -> None:
        from cloudet.registration.named_faces import member_for, save_faces

        name = str(name).strip()
        if not name:
            raise UserError("give the face a name")
        faces = self.faces
        for key in keys:
            if key not in self.planes:
                raise UserError(f"{key[0]}/{key[2]} is not read: show its scan first")
            try:
                faces = faces.with_member(name, member_for(self.planes, *key))
            except ValueError as e:
                raise UserError(str(e)) from e
        save_faces(self._root(), faces)  # a value replaced, then written whole
        self.faces = faces
        self.fill_names()
        self.win._view_inputs_changed()
        self.win._status(f"face {name!r}: {len(faces.faces[name])} plane(s)")

    def remove_selected_member(self) -> None:
        from cloudet.registration.named_faces import save_faces

        item = self.tree.currentItem()
        data = None if item is None else item.data(0, Qt.UserRole)
        if not data or data[0] != "member":
            raise UserError("select a plane under a name in the list")
        _kind, name, key = data
        faces = self.faces.without_member(name, key)
        save_faces(self._root(), faces)
        self.faces = faces
        self.fill_names()
        self.win._view_inputs_changed()

    def suggest(self) -> None:
        from cloudet.reduction.multiscan import suggest_face_merges

        root = self._root()
        kw = dict(require_overlap=False, max_angle_deg=0.5, max_gap_mm=1.0) if self.overlap_cb.isChecked() else {}
        self.suggestions = self.win._compute_with_pump(
            lambda: suggest_face_merges(root, phases=("register", "measure"), **kw))
        t = self.suggest_table
        t.setRowCount(len(self.suggestions))
        for i, s in enumerate(self.suggestions):
            vals = (s["faces"][0], s["faces"][1], f"{s['angle_deg']:.3f}", f"{s['gap_mm'] * 1e3:+.0f}",
                    f"{s['centre_distance_mm']:.0f}", f"{s['overlap'] * 100:.0f}%", f"{s['ratio']:+.2f}")
            for j, v in enumerate(vals):
                t.setItem(i, j, QTableWidgetItem(v))
        self.win._status(f"{len(self.suggestions)} candidate(s): check them, then add the ones that are one face")

    def add_suggestion(self) -> None:
        row = self.suggest_table.currentRow()
        if row < 0 or row >= len(self.suggestions):
            raise UserError("select a candidate first")
        keys = [(o["scan"], o["phase"], o["name"], int(o["plane_index"])) for o in self.suggestions[row]["spec"]["scans"]]
        missing = [k for k in keys if k not in self.planes]
        if missing:
            raise UserError(f"show {', '.join(sorted({k[0] for k in missing}))} first (its planes are read when shown)")
        self._add(self.name_combo.currentText(), keys)

    # ------------------------------------------------------------------ names

    def fill_names(self) -> None:
        from cloudet.registration.named_faces import check_faces, compare_members

        if self.tree is None:
            return
        faces = self.faces
        self.tree.blockSignals(True)
        self.tree.clear()
        keep = self.name_combo.currentText()
        self.name_combo.blockSignals(True)
        self.name_combo.clear()
        names = [] if faces is None else faces.names()
        self.name_combo.addItems(names)
        self.name_combo.setCurrentText(keep)
        self.name_combo.blockSignals(False)
        warnings = []
        checks = check_faces(faces, self.planes) if faces is not None else {}
        for i, name in enumerate(names):
            top = QTreeWidgetItem([name, "", "", "", "", ""])
            top.setData(0, Qt.UserRole, ("name", name))
            top.setForeground(0, QBrush(QColor(NAME_COLOURS[i % len(NAME_COLOURS)])))
            for c in checks.get(name, []):
                m, q = c.member, c.quality or {}
                read = m.key in self.planes or c.status != "missing" or m.scan in self._signatures
                status = c.status if read else "not shown"
                frac = q.get("inlier_fraction")
                child = QTreeWidgetItem([m.label, f"{q['n_points']:,}" if q else "",
                                         f"{frac * 100:.0f}%" if frac is not None else "",
                                         f"{q['mad_um']:.0f}" if q else "", f"{status} {q.get('status', '')}".strip(), ""])
                child.setData(0, Qt.UserRole, ("member", name, m.key))
                if status in ("changed", "missing"):
                    child.setForeground(4, QBrush(QColor("#b91c1c")))
                    warnings.append(f"{name}: {m.label} {'was refitted since it was named' if status == 'changed' else 'is gone'}")
                top.addChild(child)
            if self.win._ms_root is not None:
                try:
                    rows = compare_members(self.win._ms_root, faces, name, self.planes)
                except (OSError, ValueError, KeyError):
                    rows = []
                for r in rows:
                    pair = QTreeWidgetItem([f"{r['a']} → {r['b']}", "", "", "", f"{r['angle_deg']:.3f}°",
                                            f"{r['diff_um']:+.0f} / {r['sigma_um']:.0f} / {r['ratio']:+.2f}"])
                    pair.setData(0, Qt.UserRole, ("pair", name))
                    if abs(r["ratio"]) > 3:
                        for col in (0, 5):
                            pair.setForeground(col, QBrush(QColor("#b91c1c")))
                            f = pair.font(col)
                            f.setBold(True)
                            pair.setFont(col, f)
                    top.addChild(pair)
            self.tree.addTopLevelItem(top)
            top.setExpanded(True)
        self.tree.blockSignals(False)
        self._warn(warnings)

    def _warn(self, lines: list[str]) -> None:
        if self.warn_label is None:
            return
        self.warn_label.setText("\n".join(f"⚠ {w}" for w in lines))
        self.warn_label.setVisible(bool(lines))

    def selected_names(self) -> list[str]:
        out = []
        for item in self.tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data and data[0] == "name":
                out.append(data[1])
        return out

    def _on_tree_selection(self) -> None:
        names = self.selected_names()
        if len(names) != 2:
            self.relation_label.setText("select two names for their distance and angle")
            return
        self.relation(*names)

    def relation(self, a: str, b: str) -> dict:
        from cloudet.reduction.multiscan import face_relation
        from cloudet.registration.named_faces import recipe_from_faces

        root = self._root()
        recipe = recipe_from_faces(self.faces, [a, b])
        r = self.win._compute_with_pump(lambda: face_relation(root, recipe, a, b))

        def f(v, scale=1.0):
            return "—" if v is None else f"{v * scale:.0f}"

        self.relation_label.setText(
            f"{b} from {a}: {r['distance_um']:.0f} µm, 1σ {f(r['distance_sigma_total_um'])} µm (connection "
            f"{f(r['distance_sigma_connection_um'])}, fit {f(r['distance_sigma_fit_um'])}, photogrammetry "
            f"{f(r['distance_sigma_photogrammetry_um'])}); angle {r['angle_deg']:.3f}°, 1σ "
            f"{f(r['angle_sigma_total_deg'], 1e3)} mdeg (connection {f(r['angle_sigma_connection_deg'], 1e3)}, "
            f"fit {f(r['angle_sigma_fit_deg'], 1e3)})"
            + "".join(f"\n⚠ {w}" for w in r["warnings"]))
        return r

    # ------------------------------------------------------------------ layer (view listener)

    def sync_layer(self) -> None:
        """Draw the shown scans' planes as their inlier points over the 3D view (open scan's frame),
        coloured by name; only when their inputs changed."""
        plotter = self.win.plotter
        if plotter is None:
            return
        cur = self.win._ms_current
        tf = self.win.scans_panel._ms_transforms
        on = self.layer_cb is not None and self.layer_cb.isChecked() and self.win._ms_phase == "measure"
        shown = self.shown_scans() if on else []
        keys = sorted(k for k in self.planes if k[0] in shown and k[0] in tf)
        key = None if not keys or cur not in tf else (tuple(keys), id(self.faces), cur, id(tf),
                                                      None if self.win._view_frame is None else id(self.win._view_frame))
        if key == self._layer_key:
            return
        self._layer_key = key
        plotter.remove_actor(LAYER_ACTOR, render=False)
        self._layer_points, self._layer_index, self._layer_keys = None, None, []
        if key is None:
            return
        import pyvista as pv

        from cloudet.ui.view_coords import to_view_points

        names = self.faces.names() if self.faces is not None else []
        to_open = np.linalg.inv(tf[cur])
        pts, cols, idx = [], [], []
        rng = np.random.default_rng(0)
        for j, k in enumerate(keys):
            p = self.planes[k][1]["points"]
            if len(p) > MAX_LAYER_POINTS:
                p = p[np.sort(rng.choice(len(p), MAX_LAYER_POINTS, replace=False))]
            M = to_open @ tf[k[0]]
            pts.append(p @ M[:3, :3].T + M[:3, 3])
            name = self.faces.name_of(k) if self.faces is not None else None
            colour = (NAME_COLOURS[names.index(name) % len(NAME_COLOURS)] if name
                      else self.win.scans_panel._ms_scan_color(k[0]))
            cols.append(np.tile(_rgb(colour), (len(p), 1)))
            idx.append(np.full(len(p), j))
        P = to_view_points(self.win._view_frame, np.vstack(pts))
        cloud = pv.PolyData(P)
        cloud["rgb"] = np.vstack(cols)
        v = self.win.settings.view
        plotter.add_mesh(cloud, scalars="rgb", rgb=True, name=LAYER_ACTOR, point_size=float(v.base_point_size) + 1,
                         render_points_as_spheres=False, reset_camera=False, pickable=True, render=False)
        self._layer_points, self._layer_index, self._layer_keys = P, np.concatenate(idx), keys

    def on_workspace(self, workspace: str) -> None:
        """Back in Measure: the planes of shown scans whose groups changed (a refit in Mark) are read
        again and the names checked against them (once the dock has read any)."""
        if workspace == "measure" and self._signatures and self.win._ms_root is not None:
            self.refresh()

    def wants_pick(self) -> bool:
        return self.select_btn is not None and self.select_btn.isChecked() and self.win._ms_phase == "measure"
