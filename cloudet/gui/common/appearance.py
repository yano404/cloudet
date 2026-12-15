"""Install the application's shared appearance once."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication
import pyqtgraph as pg


SEPARATOR_PX = 7  # Width of the drag target for dock and Review separators.
PROBLEM_COLOUR = "#b00020"
CAUTION_COLOUR = "#b45309"
QUIET_COLOUR = "#555555"
OPERAND_COLOURS = ("#747980", "#b5bac2")  # Geometry the user picks, on light and dark backgrounds.
RESULT_COLOURS = ("#256ad9", "#85b5ff")  # Geometry produced by the operation, on light and dark backgrounds.
_MID_LIGHTNESS = 128  # Midpoint of Qt's integer lightness scale.
DEFAULT_DIFFERENCE_COLOURS = "CET-D1"
DIFFERENCE_COLOURS = (DEFAULT_DIFFERENCE_COLOURS, "RdBu")

# ColorBrewer RdBu in blue-to-red order to keep the sign convention.
_RDBU = (
    "#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
    "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f",
)

_REVIEW_CONTROLS = ", ".join(
    f"QWidget#{header} {control}"
    for header in ("zoomControls", "mapControls")
    for control in ("QComboBox", "QCheckBox", "QLabel", "QPushButton", "QDoubleSpinBox")
)

def muted_text(palette):
    """Blend the text and background roles for readable secondary text."""
    foreground, background = palette.color(QPalette.Text), palette.color(QPalette.Base)
    text_weight = 0.64  # Keep captions softer than headings while retaining contrast.
    return QColor.fromRgbF(*(text_weight * text + (1 - text_weight) * base
                             for text, base in zip(foreground.getRgbF(), background.getRgbF())))


def geometry_colours(palette):
    """Return the operand and result colours for diagrams on the base palette role."""
    dark = palette.color(QPalette.Base).lightness() < _MID_LIGHTNESS
    return QColor(OPERAND_COLOURS[dark]), QColor(RESULT_COLOURS[dark])


def _appearance(palette):
    return f"""
QLabel#card, QFrame#card, QFrame#activeCard {{
    background: palette(base);
    border: 1px solid palette(mid);
    border-radius: 4px;
}}
QFrame#activeCard {{
    border: 1px solid palette(highlight);
}}
QPushButton#choiceSlot {{
    text-align: left;
    padding: 4px;
    border-radius: 4px;
    background: palette(base);
    border: 1px solid palette(mid);
}}
QPushButton#choiceSlot:checked {{
    background: palette(alternate-base);
    border-color: palette(highlight);
}}
QLabel#card {{ padding: 6px; }}
QFrame#emptyScenePrompt {{ background: #121212; }}
QFrame#emptyScenePrompt QLabel#sectionTitle {{ color: #f1f1f1; font-size: 14px; font-weight: 400; }}
QFrame#emptyScenePrompt QLabel#viewportPromptDetail {{ color: #b1b1b1; font-size: 13px; }}
QFrame#emptyScenePrompt QPushButton {{
    color: #222; background: white; border: 1px solid #b1b1b1; border-radius: 4px;
}}
QFrame#emptyScenePrompt QPushButton:pressed {{ background: #dedede; }}
QFrame#emptyScenePrompt QPushButton:focus {{ border-color: palette(highlight); }}
QFrame#emptyScenePrompt QPushButton:disabled {{ color: #777; background: #ddd; }}
QLabel#sectionTitle, QToolButton#sectionTitle {{
    color: palette(text);
    font-size: 11px;
    font-weight: 700;
}}
QToolButton#sectionTitle {{ border: none; background: transparent; padding: 0; }}
QToolButton#sectionTitle:hover {{ color: palette(highlight); }}
QLabel#muted {{ color: {muted_text(palette).name()}; }}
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
"""


def install_appearance():
    """Apply common window roles and keep them in step with the system palette."""
    app = QApplication.instance()
    if not app.property("cloudetAppearance"):
        app.setStyleSheet(_appearance(app.palette()))
        # Reapply the sheet so styled children release the previous palette.
        app.paletteChanged.connect(lambda palette: app.setStyleSheet(_appearance(palette)))
        app.setProperty("cloudetAppearance", True)


def difference_colormap(name=DEFAULT_DIFFERENCE_COLOURS):
    """Map negative geometric differences to blue and positive ones to red about zero."""
    if name == "RdBu":
        return pg.ColorMap(None, _RDBU, name=name)
    return pg.colormap.get(DEFAULT_DIFFERENCE_COLOURS)
