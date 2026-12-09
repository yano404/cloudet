"""R2 / R3: the Scans tab — scan › its overlaps (:mod:`cloudet.app2.overlaps`). Compute overlaps runs the current
computation (:func:`cloudet.registration.run.compute_edges`, off the UI thread). Choosing an overlap shows where
its ICP looks (R3, 12-02): the two scans faint and the ICP's points coloured by their face, in the 3D view; its
card gives the ICP's numbers, what it holds (the Pre-check's sentence), its test, its use (the same switch as the
OBSERVATIONS table's) and a Review button per face: the old window's Review of that face below the 3D view,
the two scans placed by the joint solution or by this overlap alone."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QDateTime, Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.se3 import transform_point, transform_rows
from cloudet.ui.errors import UserError
from cloudet.ui.workers import ComputeWorker

__all__ = ["ScansTab"]

ORANGE, GREY, RED = QColor("#b45309"), QColor(140, 140, 140), QColor("#b00020")


def _position_history_text(entry):
    stamp = QDateTime.fromString(entry.get("at", ""), Qt.ISODate)
    local = stamp.toLocalTime().toString("yyyy-MM-dd HH:mm") if stamp.isValid() else "Date unknown"
    event = entry.get("event", "")
    actor = entry.get("decided_by", "")
    if event == "migrated named position":
        return f"{local} · made from the old position file"
    if event.startswith("name changed from "):
        event = "renamed from " + event.removeprefix("name changed from ")
    actor_label = {"edited": "by hand", "changed by hand": "by hand",
                   "default accepted": "default accepted"}.get(actor)
    return f"{local} · {event}" + (f" ({actor_label})" if actor_label else "")


class ScansTab:
    def __init__(self, win):
        self._d_clouds: dict = {}  # the ICP's thinned clouds read for the faces' d ((scan, voxel) -> points)
        self.win = win
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        t = QTreeWidget()
        t.setHeaderLabels(["position › scan · cones · stickers", "flag"])
        t.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        t.itemChanged.connect(lambda item, col: self.win.guard(lambda: self._edit_position(item, col)))
        t.setColumnWidth(0, 190)
        t.setToolTip("Each scan with its overlaps. flag: ✓ used; ⚠ the adjustment in use's leave-one-out test "
                     "below the project threshold; excluded: left out by a decision (why: on the card); not used: the ICP result or the "
                     "settings; * the adjustment in use differs from the next Adjust (press Adjust).")
        t.currentItemChanged.connect(lambda cur, _p: self.win.guard(lambda: self.selected(cur)))
        lay.addWidget(t, 1)
        self.tree = t
        self.compute_btn = QPushButton("Compute overlaps")
        self.compute_btn.setToolTip("ICP between every overlapping pair of enabled scans (pairs computed before and "
                                    "unchanged are reused); the overlaps left out stay out")
        self.compute_btn.clicked.connect(lambda: self.win.guard(self.compute))
        lay.addWidget(self.compute_btn)
        positions = QGridLayout()
        self.position_buttons = []
        for col, (text, action) in enumerate((("New position…", self.new_position),
                                              ("Move to position…", self.move_selected))):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, fn=action: self.win.guard(fn))
            button.setSizePolicy(QSizePolicy.Ignored, button.sizePolicy().verticalPolicy())
            positions.addWidget(button, 0, col)
            self.position_buttons.append(button)
            positions.setColumnStretch(col, 1)
            if action == self.move_selected:
                self.move_button = button
                button.setEnabled(False)
        lay.addLayout(positions)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(self.summary.fontMetrics().height())
        self.summary.setObjectName("muted")
        lay.addWidget(self.summary)
        self.rows = []
        self.edges = None
        self.exclusions = []
        self.worker = None
        self.review_worker = None
        self.look_result = None
        self.items: dict = {}  # (scan, pair) -> overlap item
        self.nodes: dict = {}  # position, scan, cone and sticker items
        self.position_card = QWidget()
        card = QVBoxLayout(self.position_card)
        card.addWidget(QLabel("SELECTED POSITION"))
        card.addWidget(QLabel("NAME"))
        self.name_editor = QLineEdit()
        self.name_editor.editingFinished.connect(lambda: win.guard(self._rename_from_card))
        card.addWidget(self.name_editor)
        card.addWidget(QLabel("MEASURED HERE"))
        self.measured = QLabel()
        self.measured.setWordWrap(True)
        card.addWidget(self.measured)
        for label, fn in (("Change scans…", self.change_scans), ("Change cones…", self.change_cones)):
            button = QPushButton(label)
            button.clicked.connect(lambda _=False, f=fn: win.guard(lambda: f(self.card_pid)))
            card.addWidget(button)
        self.history = QLabel()
        self.pose_label = QLabel()
        for title, detail in (("HOW IT WAS MADE", self.history), ("POSE", self.pose_label)):
            card.addWidget(QLabel(title))
            detail.setTextFormat(Qt.PlainText)
            detail.setWordWrap(True)
            card.addWidget(detail)
        card.addStretch()
        self.card_pid = ""

    def shown(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        self.compute_btn.setEnabled(not self.win.read_only and self.worker is None)
        for button in self.position_buttons:
            button.setEnabled(not self.win.read_only)
        from cloudet.app2.observations import short_scan, sticker_pairs
        from cloudet.app2.overlaps import overlap_rows
        from cloudet.register.position_edits import cone_files
        from cloudet.data.markers import load_markers
        from cloudet.data.overlap_exclusions import load_edge_exclusions
        from cloudet.register.overlaps import load_edges_for_browser, overlap_settings_changed

        root = self.win.project_root
        self.edges = load_edges_for_browser(root, self.win.scans)
        try:
            self.exclusions = load_edge_exclusions(root)
            bad = ""
        except (OSError, ValueError) as e:
            self.exclusions, bad = [], f" The overlaps left out cannot be read ({e}): Adjust will refuse."
        self.rows = overlap_rows(self.edges, self.win.settings.registration, self.exclusions, self.win.registration_doc,
                                 positions=self.win.scans.position_representatives())
        cur = self.current_pair()
        selected = self.tree.currentItem()
        selected_key = selected.data(0, Qt.UserRole) if selected else None
        markers = load_markers(root)
        self.files = cone_files(markers, self.win.scans)
        self.pairs = sticker_pairs(root)
        self.stickers = {}
        for obs in markers or ():
            if obs.kind == "sticker" and obs.scan in self.win.scans:
                pid = self.win.scans.get(obs.scan).position_key
                self.stickers.setdefault(pid, {}).setdefault(obs.marker, []).append(obs)
        t = self.tree
        t.blockSignals(True)
        t.clear()
        self.items = {}
        self.nodes = {}
        parents = {}
        scans = self.win.scans
        for pid, name in [(p.id, p.name) for p in scans.positions] + [("", "Not in a position")]:
            members = scans.members(pid) if pid else [s for s in scans if not s.position_key]
            count = sum(len(rows) for (key, _), rows in self.files.items() if key == pid)
            flag = f"{len(members)} scans · {count} cones" if members or not pid else f"no scan · {count} cones"
            node = QTreeWidgetItem([name, flag])
            flag += f" · {len(self.stickers.get(pid, {}))} stickers"
            node.setText(1, flag)
            node.setData(0, Qt.UserRole, ("position", pid))
            if pid:
                if not self.win.read_only:
                    node.setFlags(node.flags() | Qt.ItemIsEditable)
            if pid and not members:
                node.setForeground(0, QBrush(ORANGE))
            t.addTopLevelItem(node)
            node.setExpanded(not pid or bool(selected_key and selected_key[:2] == ("position", pid)))
            parents[pid] = node
            self.nodes["position", pid] = node
        for s in scans:
            mine = [r for r in self.rows if s.id in r.pair]
            top = QTreeWidgetItem([s.id, "overlaps " + " · ".join(r.label().replace(" ↔ ", "–") for r in mine)
                                   if mine else "no overlap"])
            top.setData(0, Qt.UserRole, ("scan", s.id))
            self.nodes["scan", s.id] = top
            for r in mine:
                flag = "same position: not used" if r.why == "same device position (shared pose)" else r.flag()
                ch = QTreeWidgetItem([r.label(), flag])
                ch.setData(0, Qt.UserRole, ("overlap", r.source, r.target))
                ch.setToolTip(1, r.adjust_now())
                if not r.used_next:
                    for c in (0, 1):
                        ch.setForeground(c, QBrush(GREY))
                top.addChild(ch)
                self.items[(s.id, r.pair)] = ch
            parents.get(s.position_key, parents[""]).addChild(top)
        for (pid, filename), rows in self.files.items():
            flag = f"{len(rows)}" if not pid or scans.members(pid) else "not used: no scan"
            node = QTreeWidgetItem([f"cones · {filename}", flag])
            node.setData(0, Qt.UserRole, ("cone file", pid, filename))
            self.nodes["cone file", pid, filename] = node
            parents.get(pid, parents[""]).addChild(node)
            for obs in rows:
                child = QTreeWidgetItem([obs.marker, ""])
                child.setData(0, Qt.UserRole, ("cone", pid, filename, obs.marker))
                node.addChild(child)
                self.nodes["cone", pid, filename, obs.marker] = child
        for pid, parent in parents.items():
            observations = self.stickers.get(pid, {})
            names = sorted(observations)
            group = QTreeWidgetItem(["stickers", f"{len(names)} · {sum(n in self.pairs for n in names)} paired"])
            parent.addChild(group)
            group.setData(0, Qt.UserRole, ("stickers", pid))
            self.nodes["stickers", pid] = group
            for name in names:
                seen = sorted({short_scan(o.scan) for o in observations[name]})
                pair = self.pairs.get(name)
                label = f"{name} → {pair.photo}" if pair else f"{name} · no photogrammetry point"
                item = QTreeWidgetItem(group, [label, " · ".join(seen)])
                item.setData(0, Qt.UserRole, ("sticker", pid, name))
                self.nodes["sticker", pid, name] = item
                if pair is None:
                    item.setForeground(0, QBrush(GREY))
        t.blockSignals(False)
        n_used = sum(r.used_next for r in self.rows)
        n_ex = sum(r.excluded for r in self.rows)
        n_diff = sum(r.differs for r in self.rows)
        counts = (f"{len(scans.positions)} positions · {len(scans)} scans · "
                  f"{sum(map(len, self.files.values()))} cone values\n"
                  f"overlaps: {len(self.rows)} · used {n_used} · unticked {n_ex} · by the rule {sum(r.by_rule for r in self.rows)}")
        self.summary.setToolTip(counts)
        missing = [p.name for p in scans.positions if not scans.members(p.id)]
        notices = [f"no scan: {', '.join(missing)}" if missing else "",
                   "No overlaps yet (Compute overlaps)." if not self.edges or not self.edges.records else "",
                   "ICP settings have changed. Run Compute overlaps."
                   if self.win.settings.registration.use_edges
                   and overlap_settings_changed(root, self.win.settings.registration) else "",
                   "Overlap use is off in the settings." if not self.win.settings.registration.use_edges else "",
                   f"{n_diff} treated otherwise by the solution shown" if n_diff else "", bad.strip()]
        self.summary.setText("\n".join(filter(None, notices)))
        found = next((it for key, it in self.items.items() if len(key) == 2 and key[1] == cur), None) if cur else None
        found = found or self.nodes.get(selected_key)
        if found is not None:
            parent = found.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
            t.setCurrentItem(found)
        else:
            self.selected(None)

    def _edit_position(self, item, col):
        key = item.data(0, Qt.UserRole)
        if not key or key[0] != "position" or not key[1]:
            return
        if col == 1:
            self.refresh()
        elif item.text(0).strip() != self.win.scans.position_name(key[1]):
            self.rename(key[1], item.text(0))

    def _rename_from_card(self):
        if self.card_pid:
            self.rename(self.card_pid, self.name_editor.text())

    def rename(self, pid, name):
        self.win.require_editable()
        from cloudet.register.position_edits import edit_position

        old = self.win.scans.position_name(pid)
        if not name.strip():
            self.name_editor.setText(old)
            self.refresh()
        elif name.strip() != old:
            edit_position(self.win.project_root, pid, name.strip())
            self.win.inputs_changed()
        else:
            self.name_editor.setText(old)

    def new_position(self):
        self.win.require_editable()
        from cloudet.register.position_edits import edit_position

        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("New position")
        dlg.setLabelText("Name:")
        if self.win.run_dialog(dlg) == QDialog.Accepted and dlg.textValue().strip():
            key = edit_position(self.win.project_root, None, dlg.textValue().strip())
            self.win.inputs_changed()
            self.tree.setCurrentItem(self.nodes.get(("position", key)))

    def _destination(self):
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Move to position")
        dlg.setLabelText("Device position:")
        choices = {f"{p.name} ({p.id[:12]})": p.id for p in self.win.scans.positions}
        choices["Not in a position"] = ""
        dlg.setComboBoxItems(list(choices))
        if self.win.run_dialog(dlg) == QDialog.Accepted:
            return choices[dlg.textValue()]
        return None

    def move_selected(self):
        self.win.require_editable()
        from cloudet.register.position_edits import move_cone_file, move_scans

        item = self.tree.currentItem()
        key = item.data(0, Qt.UserRole) if item else None
        if not key or key[0] not in ("scan", "cone file"):
            raise UserError("Select a scan or a cone file to move.")
        target = self._destination()
        if target is None:
            return
        if key[0] == "scan":
            move_scans(self.win.project_root, target, [key[1]])
        else:
            move_cone_file(self.win.project_root, key[1], key[2], target)
        self.win.inputs_changed()

    def change_scans(self, pid):
        self.win.require_editable()
        from cloudet.register.position_edits import move_scans

        dlg = QDialog(self.win)
        dlg.setWindowTitle("Scans measured at this position")
        layout = QVBoxLayout(dlg)
        choices = QListWidget()
        layout.addWidget(choices)
        for scan in self.win.scans:
            item = QListWidgetItem(scan.id, choices)
            item.setCheckState(Qt.Checked if scan.position_key == pid else Qt.Unchecked)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if self.win.run_dialog(dlg) == QDialog.Accepted:
            ids = [choices.item(i).text() for i in range(choices.count()) if choices.item(i).checkState() == Qt.Checked]
            move_scans(self.win.project_root, pid, ids, replace_members=True)
            self.win.inputs_changed()

    def change_cones(self, pid):
        self.win.require_editable()
        from cloudet.register.position_edits import move_cone_file

        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Cone file at this position")
        dlg.setLabelText("Select a file to move:")
        files = {name: key for key, name in self.files if key == pid}
        if not files:
            raise UserError("Select a cone file in the tree or import a new file.")
        dlg.setComboBoxItems(list(files))
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        filename = dlg.textValue()
        target = self._destination()
        if target is not None:
            move_cone_file(self.win.project_root, files[filename], filename, target)
            self.win.inputs_changed()

    def show_position(self, pid, filename=None, marker=None, sticker=None):
        import numpy as np

        scans = self.win.scans
        pos = next((p for p in scans.positions if p.id == pid), None)
        members = scans.members(pid) if pid else [scan for scan in scans if not scan.position_key]
        files = {name: rows for (key, name), rows in self.files.items() if key == pid}
        label = pos.name if pos else "Not in a position"
        stickers = self.stickers.get(pid, {})
        self.card_pid = pid
        self.name_editor.setText(label)
        self.name_editor.setReadOnly(pos is None)
        self.name_editor.setToolTip(f"ID {pid} (fixed). Renaming changes the label only." if pos else "—")
        self.measured.setText("\n".join([
            "scans: " + (", ".join(s.id for s in members) or "no scan"),
            "cones: " + (", ".join(f"{f} · {len(rows)}" for f, rows in files.items()) or "—"),
            f"stickers: {len(stickers)} · {sum(n in self.pairs for n in stickers)} with a photogrammetry point",
        ]))
        self.history.setText("\n".join(map(_position_history_text, pos.history[-3:])) if pos and pos.history else "—")
        self.update_pose(members)
        self.win.set_card("")
        self.win.register_right.setCurrentWidget(self.position_card)
        self.win.table.set_position(pid)
        view = self.win.view3d
        matrices = view.registered()
        rep = next((s.id for s in members if s.id in matrices), None)
        points, symbols = [], []
        if rep:
            T = matrices[rep]
            rows = (files.get(filename, []) if filename else [o for xs in files.values() for o in xs])
            for obs in rows:
                if marker and marker != obs.marker:
                    continue
                points.append((transform_point(T, np.asarray(obs.xyz)), ORANGE.name(), obs.marker))
                symbols.append("cross")
        for name, observations in stickers.items():
            if sticker is not None and sticker != name:
                continue
            pair = self.pairs.get(name)
            for obs in observations:
                T = matrices.get(obs.scan)
                if T is not None:
                    points.append((transform_point(T, np.asarray(obs.xyz)), "#193b78" if pair else GREY.name(),
                                   f"{name} · {pair.photo}" if pair else name))
                    symbols.append("filled_circle" if pair else "circle")
        view.show_focus({"scans": [s.id for s in members], "points": points, "point_symbols": symbols, "lines": [],
                         "point_sizes": {i: 7 for i, symbol in enumerate(symbols) if sticker and symbol != "cross"},
                         "label": f"{label} · cones × · stickers ● paired, ○ unpaired",
                         "scan_colour": view.colour(rep) if rep else None})

    def update_pose(self, members=None):
        if members is None:
            members = self.win.scans.members(self.card_pid)
        ids = {s.id for s in members}
        pc = self.win.precheck_result
        pose = next((r for r in pc.scans if r.scan in ids), None) if pc and pc.ok else None
        if pose is None:
            text = "—"
        elif pose.t_std_um is None:
            text = f"1σ at the centre: — ({pose.scan} is the fixed frame)"
        else:
            text = f"1σ at the centre: {pose.t_std_um:.0f} µm (Pre-check)"
        self.pose_label.setText(text)

    def select_overlap(self, pair):
        """Reveal an overlap in the tree and open its card."""
        key = frozenset(pair)
        item = next((it for (_, ids), it in self.items.items() if frozenset(ids) == key), None)
        if item is not None:
            parent = item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)

    def current_pair(self):
        it = self.tree.currentItem()
        d = None if it is None else it.data(0, Qt.UserRole)
        return (d[1], d[2]) if d and d[0] == "overlap" else None

    def row(self, pair):
        return next((r for r in self.rows if r.pair == tuple(pair)), None)

    # ---------------------------------------------------------------- the card

    def same_look(self, lk) -> bool:
        """Whether ``lk`` is the overlap looked at now: the same pair and ICP result (a look made again for the
        same overlap — after a use switched — is the same one)."""
        import numpy as np

        cur = getattr(self, "look_result", None)
        return (cur is not None and lk is not None and (cur.source, cur.target) == (lk.source, lk.target)
                and np.array_equal(cur.icp, lk.icp))

    def is_current(self, lk) -> bool:
        """Whether a result for ``lk`` may be shown: its overlap is the row chosen now and the one looked at (a job
        finishing after another row was chosen is not shown under it)."""
        return (lk is not None and self.current_pair() == (lk.source, lk.target) and self.same_look(lk)
                and self.win.tabs.currentWidget() is self.page)

    def selected(self, item) -> None:
        d = None if item is None else item.data(0, Qt.UserRole)
        self.win.project_state.select("positions", tuple(d) if d else None)
        self.move_button.setEnabled(not self.win.read_only and bool(d and d[0] in ("scan", "cone file")))
        if not d or d[0] not in ("position", "cone file", "cone", "stickers", "sticker"):
            self.win.register_right.setCurrentWidget(self.win.summary.widget)
            self.win.table.set_position(None)
        if not d:
            return
        pair = (d[1], d[2]) if d[0] == "overlap" else None
        fr = self.win.face_review
        if fr.look is not None and (pair is None or (fr.look.source, fr.look.target) != pair):
            self.win.review_left_behind()  # a Review belongs to its overlap: another row chosen, it says so
        if d[0] in ("stickers", "sticker"):
            self.show_position(d[1], sticker=d[2] if d[0] == "sticker" else None)
            return
        if d[0] in ("position", "cone file", "cone"):
            self.show_position(*d[1:])
            return
        if d[0] == "scan":
            s = self.win.scans.get(d[1])
            self.win.set_card(f"<b>SCAN {d[1]}</b> · {'registered' if d[1] in self.win.transforms else 'not registered'}",
                              [("Move to position…", self.move_selected, "Change position")],
                              tip=f"cloud: {s.cloud if s else ''}")
            self.win.view3d.show_focus({"scans": [d[1]], "points": [], "lines": [], "label": d[1]})
            return
        r = self.row((d[1], d[2]))
        if r is None:
            return
        doc, label = self.win.shown_doc()
        state = ("used in Adjust" if not (r.excluded or r.by_rule or r.setting_off) else
                 "left out" if r.excluded else "left out by the rule" if r.by_rule else "not used (setting)")
        if r.differs:
            state += " · the solution " + ("used it" if r.in_use else "left it out")
        chi = r.test_chi2 / r.test_dof if r.test_p is not None and r.test_dof else None  # the test's, with its p
        pc = self.win.precheck_result
        hold = next((o for o in (pc.overlaps if pc is not None and pc.ok else [])
                     if {o.source, o.target} == {r.source, r.target}), None)
        from cloudet.app2.panels import test_colour

        level = self.win.settings.rules.test_level(r.test_p) if r.test_p is not None else None
        mark = f"<span style='color:{test_colour(level).name()}'>● {level}</span>" if level else "—"
        test = f"χ²/dof {chi:.2f}, p {r.test_p:.2g}" if chi is not None else f"p {r.test_p:.2g}" if level else ""
        parts = [f"<b>OVERLAP {r.label()}</b> · {state}",
                 (f"ICP: {r.inliers:,} inliers · RMS {r.rms_um:.0f} µm" if r.inliers is not None and r.rms_um is not None
                  else f"ICP: {r.status} {r.why}"),
                 f"test: {mark}" + (f" · {test}" if test else "")]
        self.card_tip = "\n".join(x for x in (
            f"{r.source} → {r.target}",
            f"ICP: point-to-plane, Tukey 0.2 mm, {self.win.settings.registration.voxel_mm:g} mm voxels, "
            f"{r.blocks if r.blocks is not None else '—'} blocks of 100 mm",
            (f"weakest direction: 1σ {hold.weakest[1]:.0f} µm (Pre-check)" if hold is not None
             and hold.weakest[1] != float("inf") else
             "weakest direction: not held (Pre-check)" if hold is not None else ""),
            (f"residuals in the solution's fit: χ²/dof {r.chi2_dof:.2f}" if r.chi2_dof is not None else ""),
            f"Adjust now: {r.adjust_now()}",
            (f"the {label} " + ("used it" if r.in_use else "left it out"
                                + (f" ({r.in_use_reason})" if r.in_use_reason else "")) if r.differs else ""),
            (f"holds (Pre-check): {hold.text()}" if hold is not None else "")) if x)
        buttons = []
        # use: the same check box as the table's (switchable unless the rule or ICP left it out)
        self.card_check = None if r.by_rule else (not r.excluded, lambda on: self.include(r.pair) if on
                                                  else self.exclude(r.pair, ""))
        self.card_parts, self.card_buttons = parts, buttons
        self.win.set_card("<br>".join(parts), buttons, check=self.card_check, tip=self.card_tip)
        self.win.view3d.show_focus({"scans": [r.source, r.target], "points": [], "lines": [], "scan_opacity": 0.15,
                                    "label": f"overlap {r.label()}"})
        self.win.table.set_kind("ICP overlap")
        if r.status == "ok":
            self.look(r.pair)

    # ---------------------------------------------------------------- use (the table's switch)

    def exclude(self, pair, reason: str = "") -> None:
        """Untick an overlap's use (registration/excluded_edges.json; the reason optional)."""
        self.win.require_editable()
        from cloudet.register.use_switch import set_use

        try:
            said = set_use(self.win.project_root, ("overlap", *pair), False, reason)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def include(self, pair) -> None:
        self.win.require_editable()
        from cloudet.register.use_switch import set_use

        try:
            said = set_use(self.win.project_root, ("overlap", *pair), True)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def _changed(self, msg: str) -> None:
        self.win.refresh_from_disk()
        self.win.table.fill()
        self.refresh()
        self.selected(self.tree.currentItem())
        self.win.status(msg)

    # ---------------------------------------------------------------- compute

    def compute(self) -> None:
        self.win.require_editable()
        from cloudet.register.overlaps import compute_edges

        if self.worker is not None:
            raise UserError("overlaps are being computed")
        self.win.status_now("Computing the overlaps (ICP) and preparing Review reads …")
        self.win.refresh_from_disk(precheck=False)  # the settings as they are now
        root, params = Path(self.win.project_root), self.win.settings.registration
        self.compute_btn.setEnabled(False)
        w = ComputeWorker(lambda: compute_edges(root, params, cancelled=lambda: self.win.closed), self.page)
        w.finished.connect(lambda: self.win.finish_job(w, lambda: self._computed(w, root)))
        self.worker = w
        w.start()

    def _computed(self, w, root) -> None:
        self.worker = None
        self.compute_btn.setEnabled(not self.win.read_only)
        if self.win.closed or Path(self.win.project_root) != root:
            return
        if w.error is not None:
            raise UserError(f"overlaps not computed: {w.error}")
        self.refresh()
        self.win.status_now(f"Overlaps computed: {len(w.result.records)} pairs — Pre-check runs again")
        self.win.run_precheck()

    # ---------------------------------------------------------------- R3

    def look(self, pair) -> None:
        """Where the overlap's ICP looks (off the UI thread): its points and their faces (R3)."""
        from cloudet.register.overlap_review import face_key, look_at_overlap

        rec = None if self.edges is None else self.edges.records.get(tuple(pair))
        if rec is None or rec.result is None:
            return
        root, params, scans, cache = Path(self.win.project_root), self.win.settings.registration, self.win.scans, \
            self.win.face_cache
        key = face_key(rec, params)
        request = self.win.project_state.request("look", tuple(pair), key)

        def done(lk):
            current = None if self.edges is None else self.edges.records.get(tuple(pair))
            if (self.current_pair() != tuple(pair) or self.win.tabs.currentWidget() is not self.page
                    or current is None or current.result is None
                    or face_key(current, self.win.settings.registration) != key):
                return  # another row chosen meanwhile
            self.show_look(lk)  # the same overlap looked at again (a use switched): its d come from the cache

        self.win.status_now(f"Finding the points the ICP of {pair[0]} → {pair[1]} used …")
        self.win.start_job("look", lambda _c: look_at_overlap(root, params, scans, rec, cache), done, inputs=request)

    def show_look(self, lk) -> None:
        """Where the ICP looks: the faces shown (≥ 2 % of its points) each in its own colour and named, labelled on
        one of its points; the other points grey. The card: the ICP's numbers, the faces' table (a row chosen, or
        a coloured face clicked in 3D: its Review)."""
        from cloudet.app2.overlap_colours import UNFACED, face_colour
        from cloudet.register.overlap_faces import LABELS, face_hint, named_faces

        import numpy as np

        if not self.same_look(lk):
            self._d_clouds = {}  # read again for this overlap (cached_thinned_cloud checks they are the clouds now)
        self.look_result = lk
        self.d2 = {}  # face index (of the faces shown) -> (d Solution, d ICP only) µm from the ICP's 2 mm points
        self.highlighted = None
        T = self.win.transforms
        f = lk.found
        shown = named_faces(f)
        index = {f.faces.index(x): k for k, x in enumerate(shown)}  # a face's place among the faces shown
        lab = np.array([index.get(int(x), -1) for x in f.labels], int) if len(f.labels) else np.zeros(0, int)
        self.look_labels = lab
        clouds, labels, click_marks = [], [], []
        M = T.get(lk.target)
        if M is not None and len(f.points):
            P = transform_rows(M, f.points)
            self.look_points = P
            grey = lab < 0
            if grey.any():
                clouds.append((P[grey], UNFACED, 2))
            for k, face in enumerate(shown):
                xyz = P[lab == k]
                clouds.append((xyz, face_colour(k), 4))
                click_marks.append((k, xyz, False))
                c = transform_point(M, np.asarray(face.anchor if face.anchor is not None else face.centroid))
                labels.append((c, face_colour(k), f"face {LABELS[k]} · {face.n_points / max(f.n_overlap, 1):.0%}"))
        else:
            self.look_points = None
        r = self.row((lk.source, lk.target))
        self.look_spec = {"scans": [lk.source, lk.target], "points": labels, "lines": [], "on_pick": self.picked_in_3d,
                          "front_marks": True, "front_clouds": range(len(clouds) - len(click_marks), len(clouds)),
                          "point_symbols": ["circle"] * len(labels),
                          "clouds": clouds, "click_marks": click_marks, "scan_opacity": 0.15, "fit": "points" if labels else None,
                          "label": f"overlap {r.label() if r else ''} · the ICP's points by face (grey: no face)"}
        self.win.view3d.show_focus(self.look_spec)
        parts = list(getattr(self, "card_parts", []))
        n, nc = f.n_overlap, f.n_correspondences
        faced = int((lab >= 0).sum())
        if len(parts) > 1:  # the ICP's line, now with the correspondences it used
            parts[1] = (f"ICP: {n:,} of {nc:,} pairs ({n / max(nc, 1):.0%})"
                        + (f" · RMS {f.rms_um:.0f} µm" if f.rms_um is not None else ""))
        self.faces_share = faced / max(n, 1)
        self.faces_why = lk.why
        self.card_text_parts = parts
        self._fill_card()
        self.win.status(f"overlap {lk.source} → {lk.target}: {n:,} ICP points, {len(shown)} faces shown")
        self._d_started = __import__("time").time()
        self._next_d(lk, 0)

    def _next_d(self, lk, k) -> None:
        """The faces' d (both placements) from the ICP's 2 mm points, one face after another off the UI thread, the
        table filled as each comes; kept per ICP result and placement (the same is not computed again)."""
        import time

        from cloudet.register.overlap_residuals import faces_d
        from cloudet.register.overlap_faces import named_faces

        if not self.is_current(lk) or k >= len(named_faces(lk.found)):
            if self.is_current(lk) and k:
                self.d_seconds = time.time() - self._d_started
                self.win.status(f"the faces' d from the ICP's 2 mm points: {k} faces in {self.d_seconds:.1f} s")
            return
        root, T, voxel = Path(self.win.project_root), dict(self.win.transforms), float(self.win.settings.registration.voxel_mm)
        cache = self.win.face_d_cache
        clouds = self._d_clouds
        if k == 0:
            self.win.status_now("Measuring the faces over the ICP points …")

        def done(res):
            if not self.is_current(lk):
                return  # another row chosen meanwhile: the card is not this overlap's
            self.d2.update(res)
            self._fill_card()
            self._next_d(lk, k + 1)

        self.win.start_job("faced", lambda c: faces_d(root, lk, T, voxel, cache, clouds, c, only={k}), done)

    def _fill_card(self) -> None:
        from cloudet.app2.overlap_colours import face_colour
        from cloudet.register.overlap_faces import LABELS, face_hint, named_faces

        lk = self.look_result
        f = lk.found
        shown = named_faces(f)
        Tt = self.win.transforms.get(lk.target)

        def d(k, i):
            if k not in self.d2:
                return "…"
            v = self.d2[k][i]
            return "—" if v is None else f"{v:+.0f} µm"

        rows = [(f"face {LABELS[k]}", face_hint(x, Tt), f"{x.n_points / max(f.n_overlap, 1):.0%}", d(k, 0),
                 d(k, 1)) for k, x in enumerate(shown)]
        head = (f"<span style='color:#666'>faces · {getattr(self, 'faces_share', 0):.0%} of the ICP's points · "
                "d over the ICP's points (2 mm)</span>")
        text = "<br>".join(self.card_text_parts + [head])
        tip = (getattr(self, "card_tip", "") + "\nfaces: ≥ 2 % of the ICP's points (the rest grey: edges, steps, small "
               "cells); d: the source's side, over the cells where the ICP has points (the Review: over the whole face)"
               + (f"\n{self.faces_why}" if getattr(self, "faces_why", "") else ""))
        self.win.set_card(text, list(getattr(self, "card_buttons", [])), tip=tip,
                          check=getattr(self, "card_check", None),
                          table=(("face", "kind and direction", "of the ICP's points", "d · Solution", "d · ICP only"),
                                 rows, lambda i: self.review_face(i, "joint"), [face_colour(k) for k in range(len(rows))]))

    def highlight(self, k) -> None:
        """Face ``k`` (of the faces shown) drawn strong, the other faces faint (None: all alike); the camera kept."""
        from PySide6.QtGui import QColor

        spec = getattr(self, "look_spec", None)
        if spec is None:
            return
        self.highlighted = k
        if k is None:
            self.win.view3d.restyle({**spec, "fit": None, "keep_camera": True})
            return
        from cloudet.app2.overlap_colours import face_colour
        from cloudet.register.overlap_faces import LABELS

        chosen = face_colour(k)

        def faint(c):
            q = QColor(c)
            return QColor(int(q.red() * 0.25 + 255 * 0.75), int(q.green() * 0.25 + 255 * 0.75),
                          int(q.blue() * 0.25 + 255 * 0.75)).name()

        clouds = [(xyz, colour, 7) if colour == chosen else (xyz, faint(colour), 2) for xyz, colour, _size in spec["clouds"]]
        self.win.view3d.restyle({**spec, "clouds": clouds, "fit": None, "keep_camera": True,
                                    "label": spec["label"] + f" · face {LABELS[k]} chosen (the others faint)"})

    def picked_in_3d(self, face_index) -> None:
        self.review_face(face_index, "joint")

    def review_face(self, k: int, placement: str, look=None, *, refresh_displayed: bool = False) -> None:
        """The old window's Review of face ``k`` (of the faces shown) of the overlap looked at, the scans placed by
        the joint solution ("joint") or by this overlap alone ("alone"); reads the clouds around the face (off the
        UI thread). A curved face: not reviewed (said)."""
        from cloudet.register.overlap_review import face_review, review_start_message
        from cloudet.data.pose_files import read_pose_snapshot
        from cloudet.register.overlap_faces import LABELS, named_faces

        lk = look if look is not None else getattr(self, "look_result", None)
        faces = named_faces(lk.found) if lk is not None else ()
        if k >= len(faces):
            raise UserError("choose an overlap first (its faces are found when it is chosen)")
        self.win.status_now(review_start_message(self.win.project_root, lk, k, placement, surface=faces[k].kind))
        if not refresh_displayed and self.same_look(lk):
            self.highlight(k)
        if faces[k].kind == "curved":
            self.win.status(f"face {LABELS[k]}: not for this surface (its shape is not told: a plane or a cylinder is "
                            "reviewed)")
            return
        root = Path(self.win.project_root)
        registration = self.win.registration_doc
        missing = [s for s in (lk.source, lk.target) if s not in self.win.transforms]
        if missing:
            raise UserError(f"{', '.join(missing)} not registered: Adjust (and use the solution in Measure) first")
        label = self.win.run_name()
        rules = self.win.settings.rules
        selection = (lk.source, lk.target, k, placement)
        self.win.project_state.select("review", selection)
        pose = None if registration is None else registration.get("adjustment_id")
        request = self.win.project_state.request("review", selection, (pose, rules))

        def done(res):
            if self.win.project_state.selections.get("review") != selection or self.win.settings.rules != rules:
                return
            view = self.win.face_review
            current = self.is_current(lk)
            if refresh_displayed:
                if (view.look is not lk or (view.face_index, view.placement) != (k, placement)
                        or Path(self.win.project_root) != root or self.win.run_name() != label
                        or self.win.settings.rules != rules):
                    return
            elif not current:
                return  # another row or tab chosen meanwhile: not shown under it
            lk_now = self.look_result if current else lk
            face, gaps, to_world = res
            view.show_review(lk_now, k, placement, face, gaps, label, to_world,
                             current=current, raise_dock=not refresh_displayed)
            if current:
                view.review.draw_in_3d()
            if refresh_displayed:
                self.win.status(f"Review updated with points within {rules.review_band_mm:g} mm of the face.")
            else:
                self.win.status(f"face {LABELS[k]} of {lk.source} ↔ {lk.target}: reviewed ({placement})")

        def calculate(_cancelled):
            snapshot = read_pose_snapshot(root)
            if not snapshot.matches(registration):
                raise ValueError("The solution changed while opening Review. Choose the face again.")
            return face_review(root, lk, k, placement, snapshot, values=rules)

        self.win.start_job("review", calculate, done, inputs=request)
