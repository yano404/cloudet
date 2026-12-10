"""Present the measurements, provenance and pose of a device position."""

import numpy as np
from PySide6.QtCore import QDateTime, Qt
from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from cloudet.core.se3 import transform_point

CONE_COLOUR = "#b45309"
PAIRED_STICKER = "#193b78"
UNPAIRED_STICKER = "#8c8c8c"
SELECTED_MARK_SIZE = 7  # Screen size in pixels of the selected sticker.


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


class PositionCard:
    """Show position details and highlight what was measured there."""

    def __init__(self, win, edits):
        self.win = win
        self.edits = edits
        self.widget = QWidget()
        card = QVBoxLayout(self.widget)
        card.addWidget(QLabel("SELECTED POSITION"))
        card.addWidget(QLabel("NAME"))
        self.name_editor = QLineEdit()
        self.name_editor.editingFinished.connect(lambda: win.guard(self._rename))
        card.addWidget(self.name_editor)
        card.addWidget(QLabel("MEASURED HERE"))
        self.measured = QLabel()
        self.measured.setWordWrap(True)
        card.addWidget(self.measured)
        for label, fn in (("Change scans…", edits.change_scans), ("Change cones…", edits.change_cones)):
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

    def _rename(self):
        if self.card_pid:
            self.edits.rename(self.card_pid, self.name_editor.text())

    def show(self, membership, pid, filename=None, marker=None, sticker=None):
        """Show the selected position and the observations visible there."""
        scans = self.win.scans
        pos = next((p for p in scans.positions if p.id == pid), None)
        members = scans.members(pid) if pid else [scan for scan in scans if not scan.position_key]
        files = {name: rows for (key, name), rows in membership.files.items() if key == pid}
        label = pos.name if pos else "Not in a position"
        stickers = membership.stickers.get(pid, {})
        self.card_pid = pid
        self.name_editor.setText(label)
        self.name_editor.setReadOnly(pos is None)
        self.name_editor.setToolTip(f"ID {pid} (fixed). Renaming changes the label only." if pos else "—")
        self.measured.setText("\n".join([
            "scans: " + (", ".join(s.id for s in members) or "no scan"),
            "cones: " + (", ".join(f"{f} · {len(rows)}" for f, rows in files.items()) or "—"),
            f"stickers: {len(stickers)} · {sum(n in membership.pairs for n in stickers)} with a photogrammetry point",
        ]))
        self.history.setText("\n".join(map(_position_history_text, pos.history[-3:])) if pos and pos.history else "—")
        self.update_pose(members)
        self.win.set_card("")
        self.win.register_right.setCurrentWidget(self.widget)
        self.win.table.set_position(pid)
        self._show_scene(membership, members, files, stickers, label, filename, marker, sticker)

    def _show_scene(self, membership, members, files, stickers, label, filename, marker, sticker):
        view = self.win.view3d
        matrices = view.registered()
        representative = next((s.id for s in members if s.id in matrices), None)
        points, symbols = [], []
        if representative:
            transform = matrices[representative]
            rows = (files.get(filename, []) if filename else [o for xs in files.values() for o in xs])
            for obs in rows:
                if marker and marker != obs.marker:
                    continue
                points.append((transform_point(transform, np.asarray(obs.xyz)), CONE_COLOUR, obs.marker))
                symbols.append("cross")
        for name, observations in stickers.items():
            if sticker is not None and sticker != name:
                continue
            pair = membership.pairs.get(name)
            for obs in observations:
                transform = matrices.get(obs.scan)
                if transform is not None:
                    points.append((transform_point(transform, np.asarray(obs.xyz)), PAIRED_STICKER if pair else UNPAIRED_STICKER,
                                   f"{name} · {pair.photo}" if pair else name))
                    symbols.append("filled_circle" if pair else "circle")
        view.show_focus({"scans": [s.id for s in members], "points": points, "point_symbols": symbols, "lines": [],
                         "point_sizes": {i: SELECTED_MARK_SIZE for i, symbol in enumerate(symbols) if sticker and symbol != "cross"},
                         "label": f"{label} · cones × · stickers ● paired, ○ unpaired",
                         "scan_colour": view.colour(representative) if representative else None})

    def update_pose(self, members=None):
        """Show the latest Pre-check precision for this position."""
        if members is None:
            members = self.win.scans.members(self.card_pid)
        ids = {s.id for s in members}
        precheck = self.win.precheck_result
        pose = next((row for row in precheck.scans if row.scan in ids), None) if precheck and precheck.ok else None
        if pose is None:
            text = "—"
        elif pose.t_std_um is None:
            text = f"1σ at the centre: — ({pose.scan} is the fixed frame)"
        else:
            text = f"1σ at the centre: {pose.t_std_um:.0f} µm (Pre-check)"
        self.pose_label.setText(text)
