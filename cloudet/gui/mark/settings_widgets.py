"""Controls common to the Mark Settings forms."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QFrame, QLabel, QSpinBox, QVBoxLayout

from cloudet.gui.common.widgets import make_collapsible_card


def setting_tip(
    title: str,
    purpose: str,
    applies_to: str,
    key: str,
    *,
    larger: str = "",
    smaller: str = "",
) -> str:
    effect = ""
    if larger or smaller:
        effect = (
            "<p><b>Effect</b><br>"
            + (f"Larger: {larger}<br>" if larger else "")
            + (f"Smaller: {smaller}" if smaller else "")
            + "</p>"
        )
    return (
        "<div style='white-space: normal;'>"
        f"<b style='font-size: 13px;'>{title}</b>"
        f"<p><b>Purpose</b><br>{purpose}</p>"
        f"{effect}"
        f"<p><b>Applies to</b><br>{applies_to}</p>"
        f"<p style='color: #777;'>Internal name: <code>{key}</code></p>"
        "</div>"
    )

def decimal_spin_box(value, lo=0.0, hi=1e6, step=0.1, dec=3, tip_text=""):
    """Build a numeric setting editor with the specified precision and range."""
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(value)
    if tip_text:
        w.setToolTip(tip_text)
    return w

def integer_spin_box(value, lo=0, hi=100_000_000, tip_text=""):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(int(value))
    if tip_text:
        w.setToolTip(tip_text)
    return w

def settings_card(title: str, blurb: str = "") -> tuple[QFrame, QVBoxLayout, QFormLayout]:
    frame, vbox = make_collapsible_card(title)
    if blurb:
        note = QLabel(blurb)
        note.setObjectName("muted")
        note.setWordWrap(True)
        vbox.addWidget(note)
    form = QFormLayout()
    form.setLabelAlignment(Qt.AlignLeft)
    form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.DontWrapRows)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(4)
    vbox.addLayout(form)
    return frame, vbox, form



def settings_label(text: str, tip_text: str = "") -> QLabel:
    """Create a label in the shared visual column."""
    label = QLabel(text)
    label.setFixedWidth(205)
    label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    label.setToolTip(tip_text)
    return label
