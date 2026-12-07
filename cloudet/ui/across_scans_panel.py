"""Reduce across the scans of a multi-scan project (the Reduction dock's ACROSS SCANS card).

The computation is :mod:`cloudet.reduction.multiscan` (GUI-free, also ``cloudet reduce``): a recipe
whose faces name scans (version 3) is run on the project's Measure (or Register) faces in the
registered frame. The card shows, per result, which scans its faces come from (a merged face: all
its observations), its 1σ and parts (scan connection, plane fit, photogrammetry), and the warnings
(faces in an accepted ICP overlap) and notes. The per-scan Reduce panel above is unchanged.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from cloudet.ui.errors import UserError
from cloudet.ui.widgets import make_collapsible_card

COLUMNS = ("Entity", "Kind", "Faces (scan/group)", "1σ", "connection", "fit", "photo", "1σ x / y / z", "Note")


def result_rows(result) -> list[tuple[str, ...]]:
    """One table row per plane, line, point and measure of a reduction across scans: its id, kind,
    the scans and groups its face comes from (merged faces: every observation, with χ²/dof), its 1σ
    (a point's: along its largest direction) and parts in µm (angles: millidegrees), a point's 1σ along
    x, y and z (µm), and its note."""
    rows = []

    def axes(sig: dict) -> str:
        a = sig.get("axes_mm")
        return "" if not a else " / ".join(f"{x * 1e3:.1f}" for x in a)

    def num(sig: dict, part: str) -> str:
        unit = "deg" if "total_deg" in sig else "mm"
        v = sig.get(f"{part}_{unit}")
        return "—" if v is None else f"{v * 1e3:.1f}"

    for kind, recs in (("plane", result.planes), ("line", result.lines), ("point", result.points)):
        for eid, rec in recs.items():
            picks = []
            sig = rec.get("sigma") or {}
            obs = rec.get("observations") or []
            faces = " + ".join(f"{o['scan']}/{o['group']}" for o in obs)
            merge = rec.get("merge")
            if merge:
                faces += f"  (merged {len(obs)}: χ² {merge['chi2']:.1f}/{merge['dof']})"
            picks = [f"⚠ {s}: {pc['why']}" for s, pc in (rec.get("pick_check") or {}).items() if pc.get("warn")]
            note = "; ".join([x for x in [sig.get("note", "")] + (picks if kind == "plane" else []) if x])
            rows.append((eid, kind, faces or "(constructed)", num(sig, "total"), num(sig, "connection"),
                         num(sig, "fit"), num(sig, "photogrammetry"), axes(sig), note))
    for m in result.measures or []:
        sig = m.get("sigma") or {}
        rows.append((str(m["id"]), f"{m['op']} = {m['value']:.4f} {m.get('unit', '')}".strip(), "", num(sig, "total"),
                     num(sig, "connection"), num(sig, "fit"), num(sig, "photogrammetry"), "", sig.get("note", "")))
    return rows


class AcrossScansPanel:
    """The ACROSS SCANS card: open a multi-scan recipe, run it, see the 1σ per result."""

    card = None
    table = None
    recipe_label = None
    phase_combo = None
    info_label = None
    warn_label = None
    stale_label = None

    def __init__(self, win):
        self.win = win
        self.recipe: dict | None = None
        self.recipe_path: Path | None = None
        self.result = None
        self._project: Path | None = None  # the project the recipe and result belong to

    def build_card(self, lay: QVBoxLayout) -> None:
        card, body = make_collapsible_card("ACROSS SCANS", expanded=True)
        hint = QLabel("A recipe whose faces name scans (\"scan\" / \"scans\"), run on the whole project in the "
                      "registered frame, with a 1σ per result (µm; angles: mdeg).")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        body.addWidget(hint)
        row = QHBoxLayout()
        open_btn = QPushButton("Open recipe…")
        open_btn.setObjectName("secondaryBtn")
        open_btn.clicked.connect(lambda: self.win.guard(self.open_recipe, busy=False))
        row.addWidget(open_btn)
        suggest_btn = QPushButton("Suggest faces…")
        suggest_btn.setObjectName("secondaryBtn")
        suggest_btn.setToolTip("Faces of two scans that look like one face (nothing is merged)")
        suggest_btn.clicked.connect(lambda: self.win.guard(self.suggest_faces))
        row.addWidget(suggest_btn)
        self.phase_combo = QComboBox()
        self.phase_combo.addItem("Measure faces", "measure")
        self.phase_combo.addItem("Register faces", "register")
        row.addWidget(self.phase_combo)
        body.addLayout(row)
        row2 = QHBoxLayout()
        steps_btn = QPushButton("1σ of the steps")
        steps_btn.setObjectName("primaryBtn")
        steps_btn.setToolTip("The steps above (named faces, constructions, measures) run across the scans: "
                             "each result's 1σ from the registration and the plane fits")
        steps_btn.clicked.connect(lambda: self.win.guard(self.run_steps))
        row2.addWidget(steps_btn)
        run_btn = QPushButton("Run recipe")
        run_btn.setObjectName("secondaryBtn")
        run_btn.clicked.connect(lambda: self.win.guard(self.run))
        row2.addWidget(run_btn)
        export_btn = QPushButton("Export geometry…")
        export_btn.setObjectName("secondaryBtn")
        export_btn.clicked.connect(lambda: self.win.guard(self.export_geometry, busy=False))
        row2.addWidget(export_btn)
        body.addLayout(row2)
        self.recipe_label = QLabel("no recipe")
        self.recipe_label.setObjectName("muted")
        self.recipe_label.setWordWrap(True)
        body.addWidget(self.recipe_label)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(100)
        body.addWidget(self.table)
        self.stale_label = QLabel("")
        self.stale_label.setWordWrap(True)
        self.stale_label.setStyleSheet("color: #b91c1c; font-weight: bold;")
        self.stale_label.setVisible(False)
        body.addWidget(self.stale_label)
        self.warn_label = QLabel("")
        self.warn_label.setWordWrap(True)
        self.warn_label.setStyleSheet("color: #b45309;")
        self.warn_label.setVisible(False)
        body.addWidget(self.warn_label)
        self.info_label = QLabel("")
        self.info_label.setObjectName("muted")
        self.info_label.setWordWrap(True)
        body.addWidget(self.info_label)
        lay.addWidget(card)
        self.card = card
        card.setVisible(False)  # until a project is open (project_changed)
        self.win.signals.listen(self.win.signals.project_changed, self.sync_project)

    # ------------------------------------------------------------------ project

    def sync_project(self) -> None:
        """Shown once a project is open; the recipe and result of another project are dropped; a result
        the registration or the groups it used have moved past is marked stale."""
        if self.card is None:
            return
        root = Path(self.win.project_root).resolve()
        self.card.setVisible(True)
        if root != self._project:
            self._project = root
            self.recipe, self.recipe_path = None, None
            self.recipe_label.setText("no recipe")
            self.set_result(None)
        self.refresh_stale()

    def stale_reason(self) -> str | None:
        from cloudet.reduction.multiscan import reduction_registration_stale

        if self.result is None or self._project is None:
            return None
        return reduction_registration_stale(self.result.to_dict(), self._project)

    def refresh_stale(self) -> None:
        why = self.stale_reason()
        self.stale_label.setText("" if why is None else f"Stale: {why}")
        self.stale_label.setVisible(why is not None)

    def _root(self) -> Path:
        return Path(self.win.project_root)

    def _phase(self) -> str:
        return str(self.phase_combo.currentData()) if self.phase_combo is not None else "measure"

    # ------------------------------------------------------------------ actions

    def open_recipe(self) -> None:
        from cloudet.reduction import load_recipe
        from cloudet.reduction.multiscan import scan_face_specs

        root = self._root()
        start = str(root / "reduction")
        path, _ = QFileDialog.getOpenFileName(self.win, "Open recipe across scans", start, "Recipe (*.json)")
        if not path:
            return
        recipe = load_recipe(path)
        if scan_face_specs(recipe) is None:
            raise UserError(f"{Path(path).name}: no face names a scan (use the per-scan Reduce above)")
        self.set_recipe(recipe, Path(path))

    def set_recipe(self, recipe: dict, path: Path | None = None) -> None:
        self.recipe, self.recipe_path = recipe, path
        n = len(recipe.get("faces") or {})
        self.recipe_label.setText(f"{path.name if path else 'recipe'}: {n} face(s), "
                                  f"{len(recipe.get('construct') or [])} step(s), "
                                  f"{len(recipe.get('measures') or [])} measure(s)")
        self.set_result(None)

    def run_steps(self) -> None:
        """The reduction's steps (their recipe: faces by name, version 3) run across the scans."""
        sess = self.win.reduction
        if sess is None or not sess.bound_faces:
            raise UserError("import a named face into the steps first")
        recipe = sess.to_recipe()
        if int(recipe.get("version", 1)) < 3:
            raise UserError("the steps use the open scan's own fits: name the faces (P, Save picked face) to "
                            "get their 1σ across scans")
        self.set_recipe(recipe)
        self.run()

    def run(self) -> None:
        from cloudet.reduction.multiscan import run_multiscan_reduction

        from cloudet.reduction import load_recipe
        from cloudet.reduction.multiscan import scan_face_specs

        if self.recipe is None:
            raise UserError("open a recipe across scans first")
        if self.recipe_path is not None:  # as the file is now (it may have been edited since Open)
            self.recipe = load_recipe(self.recipe_path)
        root, recipe, phase = self._root(), self.recipe, self._phase()
        scans = sorted({o["scan"] for obs in (scan_face_specs(recipe) or {}).values() for o in obs})
        dirty = sorted(set(scans) & set(self.win.model.dirty_sids(phase=phase)))
        if dirty:
            raise UserError(f"save the groups of {', '.join(dirty)} first: the reduction reads the saved fits")
        self.win.status("reducing across scans (1σ by propagation) ...")
        result = self.win.compute_with_pump(lambda: run_multiscan_reduction(root, recipe, phase=phase))
        self.set_result(result)
        self.win.status(f"reduced across scans: {len(result_rows(result))} result(s)")

    def set_result(self, result) -> None:
        self.result = result
        rows = [] if result is None else result_rows(result)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, text in enumerate(row):
                item = QTableWidgetItem(text)
                if 3 <= j <= 7:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, item)
        self.refresh_stale()
        u = {} if result is None else (result.uncertainty or {})
        warnings = u.get("warnings") or []
        self.warn_label.setText("\n".join(f"⚠ {w}" for w in warnings))
        self.warn_label.setVisible(bool(warnings))
        if result is None:
            self.info_label.setText("")
            return
        reg = u.get("registration") or {}
        self.info_label.setText(
            f"registration of {reg.get('created')}; {u.get('phase')} faces; face error (1σ) = {u.get('face_sigma_mm', 0) * 1e3:.0f} µm"
            + ("; photogrammetry share given" if u.get("photogrammetry") else "") + "\n"
            + "\n".join(u.get("notes") or []))

    def export_geometry(self) -> None:
        from cloudet.reduction import geometry_summary_path, write_geometry_json, write_geometry_summary_json

        if self.result is None:
            raise UserError("run the recipe first")
        self.refresh_stale()
        why = self.stale_reason()
        if why is not None:
            raise UserError(f"the result is stale ({why}): run it again before exporting")
        start = str(self._root() / "reduction" / "geometry.json")
        path, _ = QFileDialog.getSaveFileName(self.win, "Export geometry across scans", start, "JSON (*.json)")
        if not path:
            return
        out = write_geometry_json(path, self.result)
        write_geometry_summary_json(geometry_summary_path(out), self.result)
        self.win.status(f"wrote {out}")

    def suggest_faces(self) -> None:
        import json

        from cloudet.reduction.multiscan import suggest_face_merges

        root, phase = self._root(), self._phase()
        got = self.win.compute_with_pump(lambda: suggest_face_merges(root, phase))
        if not got:
            QMessageBox.information(self.win, "Suggest faces", "No faces of two scans look like one face.")
            return
        text = "\n".join(f"{s['faces'][0]} + {s['faces'][1]}  (gap {s['gap_mm'] * 1e3:.0f} µm)" for s in got)
        box = QMessageBox(QMessageBox.Information, "Suggest faces",
                          f"{len(got)} pair(s) of faces look like one face (merge them in the recipe if they are):\n\n"
                          f"{text}", parent=self.win)
        box.setDetailedText("\n".join(json.dumps(s["spec"]) for s in got))
        box.exec()
