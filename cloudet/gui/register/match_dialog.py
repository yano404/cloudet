"""Edit the link between a photogrammetry point and a sticker."""

from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QLabel, QLineEdit, QRadioButton, QVBoxLayout,
)


class ChangeMatchDialog(QDialog):
    """Choose a sticker match action and record the reason."""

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
