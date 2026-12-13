"""Install the application's shared appearance once."""

from PySide6.QtWidgets import QApplication


SEPARATOR_PX = 7  # Width of the drag target for dock and Review separators.
PROBLEM_COLOUR = "#b00020"
CAUTION_COLOUR = "#b45309"
QUIET_COLOUR = "#555555"
MUTED_TEXT_COLOUR = "#666666"

_REVIEW_CONTROLS = ", ".join(
    f"QWidget#{header} {control}"
    for header in ("zoomControls", "mapControls")
    for control in ("QComboBox", "QCheckBox", "QLabel", "QPushButton", "QDoubleSpinBox")
)

_APPEARANCE = f"""
QLabel#card, QFrame#card {{
    background: palette(base);
    border: 1px solid palette(mid);
    border-radius: 4px;
}}
QLabel#card {{ padding: 6px; }}
QLabel#sectionTitle, QToolButton#sectionTitle {{
    color: palette(text);
    font-size: 11px;
    font-weight: 700;
}}
QToolButton#sectionTitle {{ border: none; background: transparent; padding: 0; }}
QToolButton#sectionTitle:hover {{ color: palette(highlight); }}
QLabel#muted {{ color: {MUTED_TEXT_COLOUR}; }}
QLabel#keyBadge {{
    border: 1px solid palette(mid);
    border-radius: 4px;
    font-size: 10px;
    font-weight: 600;
}}
QLabel#markerName {{ font-size: 11px; }}
QLabel#problemNotice {{ color: {PROBLEM_COLOUR}; }}
QLabel#cautionNotice {{ color: {CAUTION_COLOUR}; }}
QListWidget#reviewLegend {{ font-size: 11px; }}
QListWidget#reviewLegend::item {{ padding: 1px 2px; }}
{_REVIEW_CONTROLS} {{ font-size: 11px; }}
QMainWindow::separator {{
    width: {SEPARATOR_PX}px;
    height: {SEPARATOR_PX}px;
    background: palette(midlight);
}}
QMainWindow::separator:hover {{ background: palette(highlight); }}
QSplitter#reviewSplitter::handle {{ background: transparent; }}
QSplitter#reviewSplitter::handle:hover {{ background: palette(midlight); }}
QPushButton#measureStage:checked {{ background: palette(highlight); color: palette(highlighted-text); }}
"""


def install_appearance():
    """Apply common window roles without styling ordinary push buttons."""
    app = QApplication.instance()
    if not app.property("cloudetAppearance"):
        app.setStyleSheet(_APPEARANCE)
        app.setProperty("cloudetAppearance", True)
