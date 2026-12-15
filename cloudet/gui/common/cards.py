"""Group related information and its controls in a shared frame."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget


class InformationCard(QFrame):
    """Provide a consistent frame and heading for caller-supplied content."""

    def __init__(self, title="", *, margins=None, layout_type=QVBoxLayout, active=False):
        super().__init__(objectName="activeCard" if active else "card")
        content = layout_type(self)
        if margins is not None:
            content.setContentsMargins(*margins)
        if title:
            content.addWidget(QLabel(title, objectName="sectionTitle"))


class SectionCard(InformationCard):
    """A titled card whose contents may be folded by its heading."""

    expansion_changed = Signal(bool)

    def __init__(self, heading: str, *, expanded: bool = True, header_extra: QWidget | None = None, framed: bool = True):
        super().__init__(margins=(10, 8, 10, 8) if framed else (0, 0, 0, 0))
        if not framed:
            self.setObjectName("")
        card_layout = self.layout()
        card_layout.setSpacing(6 if framed else 3)

        self._heading = QToolButton(self)
        self._heading.setObjectName("sectionTitle")
        self._heading.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._heading.setText(heading)
        self._heading.setCheckable(True)
        self._heading.setChecked(expanded)
        self._heading.setAutoRaise(True)
        self._heading.setCursor(Qt.PointingHandCursor)
        self._heading.setToolTip("Click to expand or collapse this section.")

        self._body = QWidget(self)
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(6 if framed else 3)
        self._heading.toggled.connect(self._show_body)
        self._heading.toggled.connect(self.expansion_changed)
        self._show_body(expanded)

        if header_extra is None:
            card_layout.addWidget(self._heading)
        else:
            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(6)
            header.addWidget(self._heading, stretch=int(framed))
            if not framed:
                header.addStretch(1)
            header.addWidget(header_extra)
            card_layout.addLayout(header)
        card_layout.addWidget(self._body)

    def set_title(self, heading: str) -> None:
        """Change the title without affecting the open or closed state."""
        self._heading.setText(heading)

    def _show_body(self, expanded: bool) -> None:
        self._body.setVisible(expanded)
        self._heading.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.setMaximumHeight(16777215 if expanded else self._heading.sizeHint().height() + 20)


def make_collapsible_card(
    heading: str,
    *,
    expanded: bool = True,
    header_extra: QWidget | None = None,
) -> tuple[SectionCard, QVBoxLayout]:
    """Create a titled card and return its layout for content."""
    card = SectionCard(heading, expanded=expanded, header_extra=header_extra)
    return card, card.body_layout
