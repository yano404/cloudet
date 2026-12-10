"""R1c / R1d: the Objects tab — object › face › photogrammetry point ↔ its sticker › the scans observing it
(:mod:`cloudet.objects.tree`, read off the UI thread). Create from names… previews additions under the configured
rules. New object…, New face… and Move to face… edit the assignments by hand. The selected row’s card offers
Rename…, Move to object…, and the split
proposed for a stepped face (Split as proposed / Keep one face), Undo split, Match to stickers, Change… (link a point
to a sticker, exclude, use again, unlink; a reason is required and kept across matchings)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.se3 import transform_point
from cloudet.ui.errors import UserError
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.workers import ComputeWorker

__all__ = ["ChangeMatchDialog", "ObjectsTab"]

ORANGE, GREY, PURPLE = QColor("#b45309"), QColor(140, 140, 140), QColor("#7c3aed")


class ChangeMatchDialog(QDialog):
    """Change… of one photogrammetry point's match (R1d): what to do, the sticker for a link, and why (required)."""

    def __init__(self, parent, photo: str, pair, cands):
        super().__init__(parent)
        self.setWindowTitle(f"Change the match of {photo}")
        lay = QVBoxLayout(self)
        now = ("no sticker" if pair is None else f"{pair.photo} ↔ {pair.marker} ({pair.state}"
               + (f", {pair.distance_mm:.2f} mm" if pair.distance_mm is not None else "") + ")"
               + (f"\nnote: {pair.note}" if pair and pair.note else ""))
        lay.addWidget(QLabel(f"Now: {now}"))
        self.ops = QButtonGroup(self)
        self.radio = {}
        for op, text, ok in (("link", "Link to sticker", True),
                             ("exclude", "Exclude the pair (not used; the point and sticker stay unmatched)",
                              pair is not None and not pair.excluded),
                             ("include", "Use the excluded pair again", pair is not None and pair.excluded),
                             ("unlink", "Unlink (a pair linked by hand: back to the automatic matching)",
                              pair is not None and pair.fixed and not pair.excluded)):
            r = QRadioButton(text)
            r.setEnabled(ok)
            self.ops.addButton(r)
            self.radio[op] = r
            lay.addWidget(r)
        self.radio["link"].setChecked(True)
        self.sticker = QComboBox()
        self.sticker.setEditable(True)
        for m, d in cands:
            self.sticker.addItem(f"{m}  ({d:.1f} mm)", m)
        lay.addWidget(self.sticker)
        why = QLabel("why (required):")
        why.setToolTip("kept with the pair, also when matching again")
        lay.addWidget(why)
        self.reason = QLineEdit()
        lay.addWidget(self.reason)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def answer(self) -> tuple[str, str | None, str]:
        op = next(k for k, r in self.radio.items() if r.isChecked())
        text = self.sticker.currentText().strip()
        i = self.sticker.findText(text)  # a sticker typed in, not one of the list: its name as typed
        m = self.sticker.itemData(i) if i >= 0 else (text.split()[0] if text else None)
        return op, (m if op == "link" else None), self.reason.text()


class ObjectsTab:
    def __init__(self, win):
        self.win = win
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        t = QTreeWidget()
        t.setHeaderLabels(["object › face › sticker › observation", "flag"])
        t.setColumnWidth(0, 200)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.currentItemChanged.connect(lambda cur, _p: self.win.guard(lambda: self.selected(cur)))
        lay.addWidget(t, 1)
        self.tree = t
        actions = QGridLayout()
        self.create_btn = QPushButton("Create from names…")
        self.set_rules_btn = QPushButton("Name rules…")
        self.set_rules_btn.clicked.connect(lambda: self.win.guard(self.win.edit_name_rules))
        actions.addWidget(self.set_rules_btn, 0, 1)
        self.update_create_button()
        self.create_btn.clicked.connect(lambda: self.win.guard(self.create))
        actions.addWidget(self.create_btn, 0, 0)
        buttons = (
            ("Mark faces…", self.mark_faces, "Choose which object face uses each Mark plane"),
            ("New object…", self.new_object, "Add an object"),
            ("New face…", self.new_face, "Create a face on one object or under Unassigned"),
            ("Move to face…", self.move_selected_photo, "Move the selected photogrammetry points"),
            ("Match to stickers", self.match, "Match again with the project rules and keep manual links and exclusions"),
        )
        for i, (text, fn, tip) in enumerate(buttons, 2):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, f=fn: self.win.guard(f))
            actions.addWidget(button, i // 2, i % 2, 1, 2 if i == len(buttons) + 1 else 1)
        self.action_bar = actions
        for i in range(actions.count()):
            button = actions.itemAt(i).widget()
            button.setSizePolicy(QSizePolicy.Ignored, button.sizePolicy().verticalPolicy())
        actions.setColumnStretch(0, 1)
        actions.setColumnStretch(1, 1)
        lay.addLayout(actions)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(self.summary.fontMetrics().height())
        self.summary.setObjectName("muted")
        lay.addWidget(self.summary)
        self.objs = None
        self.refs = None
        self.worker = None
        self._jobs = OneAtATime(self._start)
        self._serial = 0
        self.items: dict = {}  # data tuple -> item (tests find rows)
        self.photo_pick = set()

    # ---------------------------------------------------------------- reading

    def shown(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        from cloudet.data.objects import Objects, load_objects

        root = self.win.project_root
        try:
            self.objs = load_objects(root) or Objects()
        except (OSError, ValueError) as e:
            self.objs = None
            self.tree.clear()
            self.summary.setText(f"objects/objects.json cannot be read: {e}")
            return
        self.win.refresh_name_rules()
        self.update_create_button()
        self._serial += 1
        self.win.status("Reading the objects …")
        self._jobs.request((str(root), self._serial))

    def _start(self, job) -> None:
        from cloudet.register.object_tree import load_objects_tree

        root = Path(job[0])
        w = ComputeWorker(lambda: load_objects_tree(root), self.page)
        w.finished.connect(lambda: self.win.finish_job(w, lambda: self._done(w, job)))
        self.worker = w
        w.start()

    def _done(self, w, job) -> None:
        self.worker = None
        wanted = self._jobs.done(job)
        if self.win.closed or not wanted or str(self.win.project_root) != job[0]:
            return
        if w.error is not None:
            self.summary.setText(f"the objects cannot be read: {w.error}")
            self.win.status(f"Objects not read: {w.error}")
            return
        top, summary = w.result
        self.fill(top, summary)
        if self.win.statusBar().currentMessage() == "Reading the objects …":
            self.win.status("Objects ready")

    def fill(self, top, summary) -> None:
        t = self.tree
        cur = t.currentItem().data(0, Qt.UserRole) if t.currentItem() is not None else None
        t.blockSignals(True)
        t.clear()
        self.items = {}
        self.levels = {}

        def add(parent, node):
            info = node.info
            if node.proposal is not None:  # the old window's words for a split proposed → the new window's
                from cloudet.app2.objects_ops import proposal_flag
                from cloudet.register.object_tree import proposal_words

                self.levels[node.proposal['face']] = node.proposal
                old = proposal_words(node.proposal)[0]
                info = proposal_flag(node.proposal) + info[len(old):] if info.startswith(old) else info
            item = QTreeWidgetItem([node.label, info])
            item.setData(0, Qt.UserRole, node.data)
            item.setToolTip(0, node.tip or node.label)
            item.setToolTip(1, node.tip or info)
            colour = {"near limit": ORANGE, "no sticker": GREY, "excluded": GREY, "proposed": PURPLE}.get(node.flag)
            if colour is not None:
                for c in (0, 1):
                    item.setForeground(c, QBrush(colour))
            (parent.addChild(item) if parent is not None else t.addTopLevelItem(item))
            if node.data is not None:
                self.items.setdefault(tuple(node.data), item)
            for ch in node.children:
                add(item, ch)
            return item

        for n in top:
            item = add(None, n)
            if n.data == ("unassigned photo",):
                item.setExpanded(True)
        t.blockSignals(False)
        reference_notes = self.add_references()
        self.summary.setText(reference_notes)
        self.summary.setToolTip(summary.text())
        if cur is not None and tuple(cur) in self.items:
            it = self.items[tuple(cur)]
            t.setCurrentItem(it)
            it.parent() and it.parent().setExpanded(True)

    # ---------------------------------------------------------------- REFERENCE POINTS (the cones)

    def add_references(self) -> str:
        """The tree's last section (layout design 12-01 evening): REFERENCE POINTS › Cones › each cone › each scan's
        observation (that scan's frame). Read each time (cheap; either window may have saved cones)."""
        from cloudet.register.reference_points import load_reference_points, point_sigma_text as sigma_text

        t = self.tree
        try:
            self.refs = load_reference_points(self.win.project_root)
        except (OSError, ValueError) as e:
            self.refs = None
            return f"Reference points cannot be read: {e}"
        t.blockSignals(True)
        head = QTreeWidgetItem(["REFERENCE POINTS", ""])
        head.setFlags(Qt.ItemIsEnabled)
        head.setForeground(0, QBrush(GREY))
        t.addTopLevelItem(head)
        pts = self.refs.references.points
        names = [p.name for p in pts]
        span = f"{names[0]}…{names[-1]}" if len(names) > 1 else (names[0] if names else "none")
        worlds = sum(1 for p in pts if p.world is not None)
        cones = QTreeWidgetItem([f"Cones {span}", f"{len(pts)} · world: {worlds or 'none'}"])
        cones.setData(0, Qt.UserRole, ("cones",))
        self.items[("cones",)] = cones
        for p in pts:
            scans = " · ".join(o.scan for o in p.observations)
            it = QTreeWidgetItem([p.name, scans if p.world is None else f"world: {p.world.use} · {scans}"])
            it.setData(0, Qt.UserRole, ("cone", p.name))
            self.items[("cone", p.name)] = it
            for o in p.observations:
                sig = sigma_text(o.covariance)
                ch = QTreeWidgetItem([f"{o.scan} · probe", ("" if o.use else "not used · ")
                                      + (f"σ {sig}" if sig else "σ: file default")])
                ch.setData(0, Qt.UserRole, ("cone_obs", p.name, o.scan))
                if not o.use:
                    ch.setForeground(0, QBrush(GREY))
                it.addChild(ch)
                self.items[("cone_obs", p.name, o.scan)] = ch
            cones.addChild(it)
        t.addTopLevelItem(cones)
        t.blockSignals(False)
        return "\n".join(self.refs.notes)

    def _cone_card(self, data) -> None:
        from cloudet.register.reference_points import point_sigma_text as sigma_text

        st = self.refs
        dflt = st.default_sigma_mm
        if data[0] == "cones":
            pts = st.references.points
            n_obs = sum(len(p.observations) for p in pts)
            multi = sum(1 for p in pts if len({o.scan for o in p.observations}) >= 2)
            self.win.set_card(f"<b>CONES</b> · {len(pts)} cones · {n_obs} probe values · {multi} in ≥ 2 scans<br>"
                              f"world: none (estimated from the scans)<br>σ obs: "
                              f"{'—' if dflt is None else f'{dflt:g} mm'} (file default)",
                              [("Edit in table…", lambda: self.win.inputs.edit_table("cones"), "The probe values' table")],
                              tip="σ obs: the file default unless a row has its own")
            self.win.table.select_keys([("cone", o.scan, p.name) for p in pts for o in p.observations])
            self.win.view3d.show_focus(None)
            return
        p = st.references.point(data[1])
        scan = data[2] if data[0] == "cone_obs" else None
        w = "none — estimated from the scans" if p.world is None else (
            f"({p.world.xyz[0]:.3f}, {p.world.xyz[1]:.3f}, {p.world.xyz[2]:.3f}) · used as {p.world.use}")
        obs = next((o for o in p.observations if o.scan == scan), p.observations[0] if p.observations else None)
        sig = "" if obs is None else sigma_text(obs.covariance)
        sig = f"{sig} mm (this row)" if sig else (f"{dflt:g} mm (file default)" if dflt is not None else "not given")
        src = "" if obs is None else f"<br>source: {obs.source or '—'}" + (f" · {obs.note}" if obs.note else "")
        xyz = "" if obs is None or scan is None else (f"<br>{scan}: ({obs.xyz[0]:.3f}, {obs.xyz[1]:.3f}, "
                                                       f"{obs.xyz[2]:.3f}) in its own frame")
        key = None if obs is None else ("cone", obs.scan, p.name)
        self.win.set_card(f"<b>{p.name}</b> · REFERENCE POINT<br>world: {w}<br>"
                          f"seen in: {', '.join(o.scan.replace('scan_', '') for o in p.observations) or '—'}<br>"
                          f"σ obs: {sig}",
                          [("Edit in table…", lambda: self.win.inputs.edit_table("cones", key),
                            "The probe values' table, at this row")] if key else [],
                          tip=f"use world as: none (fixed / with σ / start only: not yet)\nobservations: arm probe, each "
                              f"scan's frame{xyz.replace('<br>', chr(10))}{src.replace('<br>', chr(10))}")
        self.win.table.select_keys([("cone", o.scan, p.name) for o in p.observations])
        self._focus_cone(p, scan)

    def _focus_cone(self, p, scan) -> None:
        """Every scan's observation of the cone, registered, with an orange cross."""
        import numpy as np

        v = self.win.view3d
        T = v.registered()
        pts, scans, missing, sizes = [], [], [], {}
        for o in p.observations:
            M = T.get(o.scan)
            if M is None:
                missing.append(o.scan)
                continue
            x = transform_point(M, np.asarray(o.xyz, float))
            if o.scan == scan:
                sizes[len(pts)] = 7
            pts.append((x, ORANGE.name(), f"{p.name} · {o.scan}"))
            scans.append(o.scan)
        lines = [(pts[0][0], q[0]) for q in pts[1:]] if len(pts) >= 2 else []
        v.show_focus({"scans": scans, "points": pts, "lines": lines, "fit": "points",
                      "point_symbols": ["cross"] * len(pts), "point_sizes": sizes,
                      "label": f"reference point {p.name}" + (f" (not registered: {', '.join(missing)})" if missing else "")})

    # ---------------------------------------------------------------- the card

    def selected(self, item) -> None:
        data = None if item is None else item.data(0, Qt.UserRole)
        self.win.project_state.select("objects", tuple(data) if data else None)
        if data and data[0] in ("cones", "cone", "cone_obs"):
            try:
                self._cone_card(data)
            except KeyError:
                self.win.set_card("the reference points are being read again …")
            return
        if not data or self.objs is None:
            return
        try:
            self._card_of(data)
        except KeyError:  # a row of the tree before the last change (it is being read again)
            self.win.set_card("the objects are being read again …")

    def _card_of(self, data) -> None:
        kind = data[0]
        o = self.objs
        if kind == "unassigned photo":
            self.win.set_card("<b>PHOTOGRAMMETRY POINTS</b>", [
                ("Select in 3D", self.pick_photo_in_3d, "Click photogrammetry points to select or deselect them"),
                ("Move to face…", self.move_selected_photo, "Choose points and their destination")])
        elif kind == "object" and data[1] is not None:
            obj = o.object(data[1])
            self.win.set_card(f"<b>OBJECT {obj.name}</b><br>faces: {len(obj.faces)} · photogrammetry points: "
                              f"{sum(len(f.photo) for f in obj.faces)}",
                              [("Rename…", lambda: self.ask_rename("object", obj.id, obj.name), "A new name")],
                              tip=f"id {obj.id}")
        elif kind == "face":
            f = o.face(data[1])
            owner = o.owner(f.id)
            pr = self.levels.get(f.id)
            text = f"<b>FACE {owner.name if owner else 'Unassigned'} › {f.name}</b><br>photogrammetry points: {len(f.photo)}"
            face_tip = f"made by {(f.made or {}).get('by', '?')}"
            buttons = [("Rename…", lambda: self.ask_rename("face", f.id, f.name), "A new name"),
                       ("Move to object…", lambda: self.ask_move_face(f.id), "Another object holds this face")]
            if pr is not None:
                from cloudet.app2.objects_ops import proposal_text

                text += "<br><span style='color:#7c3aed'>" + proposal_text(pr) + "</span>"
                face_tip += "\ndistance from the largest level's plane: " + ", ".join(
                    f"{k} {v:+.1f}" for k, v in pr["distance_mm"].items())
                if "follows_name_rules" in pr:
                    face_tip += "\nFollows the project's face rules: " + ("yes" if pr["follows_name_rules"] else "no")
                buttons += [("Split as proposed", lambda: self.edit("apply split", f.id, pr),
                             "Two (or more) faces, as the points' positions propose"),
                            ("Keep one face", lambda: self.edit("reject split", f.id, pr), "Turn the proposal down")]
            if (f.made or {}).get("by") == "split":
                of = f.made.get("of")
                buttons.append(("Undo split", lambda: self.edit("undo split", of), f"One face {of} again"))
            self.win.set_card(text, buttons, tip=face_tip)
        elif kind == "photo":
            name = data[1]
            f = o.face_of_photo(name)
            pair = self._pair(name)
            how = ("no marked sticker within the limit (information only)" if pair is None else
                   f"{pair.state} pair with {pair.marker}" + (f", {pair.distance_mm:.2f} mm" if pair.distance_mm
                                                              is not None else "")
                   + (f"<br>note: {pair.note}" if pair.note else ""))
            self.win.set_card(f"<b>{name}</b> · PHOTOGRAMMETRY POINT<br>on {f.name if f else '—'}<br>"
                              f"{self._photo_values(name)}{how}",
                              [("Edit in table…", lambda: self.win.inputs.edit_table("photogrammetry", ("photo", name)),
                                "The photogrammetry table, at this row"),
                               ("Move to face…", lambda: self.move_selected_photo(name), "Move the selected photogrammetry points"),
                               ("Change match…", lambda: self.ask_change(name), "Link to a sticker, exclude, use again, "
                                                                                "unlink (a reason is required)")])
            self.win.table.select_keys([("photo", name)])
            self._focus_photo(name, pair)
        elif kind == "obs":
            self.win.set_card(f"<b>{data[2]}</b> in {data[1]} (that scan's frame)")

    def _photo_values(self, name: str) -> str:
        """XYZ and σ per axis of a photogrammetry point (with where the σ comes from)."""
        from cloudet.gui.register.observation_rows import photo_sigma
        from cloudet.data.photogrammetry import load_photogrammetry

        try:
            pts = load_photogrammetry(self.win.project_root)
        except (OSError, ValueError):
            return ""
        p = None if pts is None else pts.get(name)
        if p is None:
            return ""
        return (f"XYZ {p.xyz[0]:.3f}, {p.xyz[1]:.3f}, {p.xyz[2]:.3f} (photogrammetry frame)<br>σ "
                f"{photo_sigma(p, pts.sigma_mm, self.win.settings.registration)}<br>")

    def _pair(self, name):
        from cloudet.data.photogrammetry import load_matches

        res = load_matches(self.win.project_root)
        return None if res is None else next((p for p in res.pairs if p.photo == name), None)

    def _focus_photo(self, name, pair) -> None:
        """The sticker's observations in the 3D view (registered), when it has one."""
        if pair is None:
            self.win.view3d.show_focus(None)
            return
        from cloudet.data.markers import load_markers

        T = self.win.view3d.registered()
        ms = load_markers(self.win.project_root)
        pts, scans = [], []
        for ob in (ms.used() if ms is not None else []):
            if ob.marker == pair.marker and ob.scan in T:
                M = T[ob.scan]
                import numpy as np

                pts.append((transform_point(M, np.asarray(ob.xyz, float)), "#193b78",
                            f"{pair.marker} · {ob.scan}"))
                scans.append(ob.scan)
        self.win.view3d.show_focus({"scans": scans, "points": pts, "lines": [], "fit": "points",
                                    "point_symbols": ["filled_circle"] * len(pts),
                                    "label": f"{name} ↔ {pair.marker}"})

    # ---------------------------------------------------------------- changes

    def edit(self, op: str, target, value=None) -> None:
        self.win.require_editable()
        from cloudet.register.object_edits import edit_objects

        try:
            edit_objects(self.win.project_root, op, target, value)
        except (KeyError, ValueError) as e:
            raise UserError(f"{op}: {e}") from e
        self.win.status(f"{op}: {target}" + (f" → {value}" if value is not None else "") + " (objects.json)")
        self.refresh()

    def update_create_button(self) -> None:
        if hasattr(self, "action_bar"):
            for index in range(self.action_bar.count()):
                self.action_bar.itemAt(index).widget().setEnabled(not self.win.read_only)
        settings = self.win.settings
        enabled = settings is not None and settings.name_rules.configured
        self.create_btn.setEnabled(enabled and not self.win.read_only)
        self.create_btn.setToolTip("Preview additions from the project's naming rules." if enabled else
                                   "No name rules yet: Name rules… first.")

    def create(self) -> None:
        self.win.require_editable()
        self.win.edit_name_rules()

    def _ask_text(self, title: str, label: str, value: str = "") -> str | None:
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle(title)
        dlg.setLabelText(label)
        dlg.setTextValue(value)
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return None
        return dlg.textValue()

    def _ask_item(self, title: str, label: str, items: list[str]) -> str | None:
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle(title)
        dlg.setLabelText(label)
        dlg.setComboBoxItems(items)
        dlg.setComboBoxEditable(False)
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return None
        return dlg.textValue()

    def ask_rename(self, what: str, target: str, old: str) -> None:
        name = self._ask_text(f"Rename the {what}", f"New name of {old}:", old)
        if name is not None and name.strip() != old:
            self.edit(f"rename {what}", target, name)

    def move_selected_photo(self, fallback=None) -> None:
        self.win.require_editable()
        names = [data[1] for item in self.tree.selectedItems()
                 if (data := item.data(0, Qt.UserRole)) and data[0] == "photo"]
        names.extend(key[1] for key in self.win.table.selected_keys() if key[0] == "photo")
        names.extend(self.photo_pick)
        if not names and fallback is not None:
            names = [fallback]
        self.ask_move_photo(names)

    def pick_photo_in_3d(self):
        import numpy as np

        from cloudet.register.object_inputs_view import photogrammetry_similarity
        from cloudet.data.photogrammetry import load_photogrammetry

        photo = load_photogrammetry(self.win.project_root)
        if not photo or not photo.points:
            raise UserError("Read the photogrammetry points first.")
        similarity = photogrammetry_similarity(self.win.project_root)
        M, t = similarity if similarity is not None else (np.eye(3), np.zeros(3))
        coordinates = np.asarray([M @ np.asarray(p.xyz) + t for p in photo.points])

        def points():
            return [(x, "#b45309" if p.name in self.photo_pick else "#193b78", p.name)
                    for x, p in zip(coordinates, photo.points)]

        def picked(name):
            self.photo_pick.symmetric_difference_update({name})
            self.win.view3d.restyle(dict(spec, points=points(), point_sizes={
                i: 7 for i, p in enumerate(photo.points) if p.name in self.photo_pick}))

        spec = {"points": points(), "scans": [], "label": "Photogrammetry points", "on_pick": picked,
                "point_symbols": ["filled_circle"] * len(photo.points),
                "click_marks": [(p.name, x[None], False) for x, p in zip(coordinates, photo.points)],
                "fit": "points"}
        self.win.view3d.show_focus(spec)

    def ask_move_photo(self, names) -> None:
        from cloudet.app2.move_photo_dialog import MovePhotoDialog
        from cloudet.data.objects import Objects, load_objects
        from cloudet.data.photogrammetry import load_photogrammetry

        root = self.win.project_root
        photo = load_photogrammetry(root)
        if not photo or not photo.points:
            raise UserError("Read the photogrammetry points first.")
        selected = {names} if isinstance(names, str) else set(names)

        def add_face():
            chosen = self.new_face()
            return load_objects(root) or Objects(), chosen

        dlg = MovePhotoDialog(self.win, photo.points, load_objects(root) or Objects(),
                              selected & {p.name for p in photo.points}, add_face)
        if self.win.run_dialog(dlg) == QDialog.Accepted and dlg.move.isEnabled():
            self.photo_pick.difference_update(dlg.selected())
            self.edit("move photo", dlg.selected(), dlg.faces.currentData())

    def ask_move_face(self, fid: str) -> None:
        choices = {o.name: o.id for o in self.objs.objects}
        choices["Unassigned"] = None
        got = self._ask_item("Move a face", f"Object for {fid}:", list(choices))
        if got:
            self.edit("move face", fid, choices[got])

    def new_object(self) -> None:
        self.win.require_editable()
        name = self._ask_text("New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            self.edit("new object", name.strip().replace(" ", "_"), name.strip())

    def new_face(self) -> str | None:
        self.win.require_editable()
        from cloudet.data.objects import Objects, load_objects

        objs = load_objects(self.win.project_root) or Objects()
        choices = {f"{obj.name} ({obj.id})": obj.id for obj in objs.objects}
        choices["Unassigned"] = None
        owner = self._ask_item("New face", "Object:", list(choices)) if objs.objects else "Unassigned"
        if owner is None:
            return
        name = self._ask_text("New face", "Face name:")
        if name and name.strip():
            self.edit("new face", choices[owner], name.strip())
            if self.objs is not None:
                oid = choices[owner]
                faces = self.objs.object(oid).faces if oid is not None else self.objs.unassigned
                return next((f.id for f in faces if f.name == name.strip()), None)
        return None

    def mark_faces(self) -> None:
        self.win.require_editable()
        from cloudet.app2.mark_faces_dialog import MarkFacesDialog
        from cloudet.register.object_edits import save_mark_assignments
        from cloudet.register.assign import assign_mark_faces
        from cloudet.data.objects import Objects, load_objects
        from cloudet.register.object_inputs_view import mark_faces

        root = Path(self.win.project_root)
        self.win.status_now("Reading the Mark planes …")
        objs = load_objects(root) or Objects()
        marks = mark_faces(root, values=self.win.settings.rules)
        before = assign_mark_faces(objs, marks).given
        self.win.status(f"Read {len(marks)} Mark planes")
        dlg = MarkFacesDialog(self.win, marks, objs.faces(), before)
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        if mark_faces(root, values=self.win.settings.rules) != marks:
            raise UserError("Mark faces changed while the table was open. Open Mark faces… again.")
        save_mark_assignments(root, marks, before, dlg.assignments())
        self.refresh()

    def match(self) -> None:
        self.win.require_editable()
        from cloudet.register.photo_matching import match_project

        self.win.status_now("Matching photogrammetry points to stickers …")
        self.win.refresh_from_disk(precheck=False)
        try:
            res = match_project(self.win.project_root, self.win.settings.registration,
                                near_mm=self.win.settings.rules.photo_near_mm)
        except (OSError, ValueError) as e:
            raise UserError(f"not matched: {e}") from e
        self.refresh()
        self.win.status(f"photogrammetry: {len(res.used_pairs())} matched, RMS {res.rms_mm * 1e3:.0f} µm, "
                        f"{len(res.unmatched_photo)} without a counterpart; pairs by hand kept")

    def ask_change(self, photo: str) -> None:
        from cloudet.register.matching import candidates

        dlg = ChangeMatchDialog(self.win, photo, self._pair(photo), candidates(self.win.project_root, photo))
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        op, marker, reason = dlg.answer()
        self.change(op, photo, marker, reason)

    def change(self, op: str, photo: str, marker: str | None, reason: str) -> None:
        from cloudet.register.matching import change_project_match

        try:
            change_project_match(self.win.project_root, op, photo, reason=reason, marker=marker)
        except (OSError, ValueError) as e:
            raise UserError(f"{photo}: not changed: {e}") from e
        self.win.status(f"{photo}: {op}" + (f" {marker}" if marker else "") + " — applies at the next Adjust")
        self.refresh()
