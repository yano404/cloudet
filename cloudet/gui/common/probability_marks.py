"""Format statistical test marks consistently across observation tables."""

from PySide6.QtGui import QColor


def test_colour(level):
    """Return the text colour for a statistical test result."""
    if level == "strong":
        return QColor("#b00020")
    if level == "suspect":
        return QColor("#b45309")
    return QColor("#555555")


def test_probability_text(probability: float) -> str:
    """Show a test probability beside its coloured marker."""
    return f"● {probability:.2g}"
