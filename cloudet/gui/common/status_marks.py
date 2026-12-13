"""Present the same result marks wherever the project shows a test."""

from typing import NamedTuple

from PySide6.QtGui import QColor

from cloudet.gui.common.appearance import CAUTION_COLOUR, PROBLEM_COLOUR, QUIET_COLOUR


class StatusMark(NamedTuple):
    """A short visible result with its semantic text colour."""

    text: str
    colour: QColor


def test_colour(level):
    """Return the text colour for a statistical test result."""
    return QColor({"strong": PROBLEM_COLOUR, "suspect": CAUTION_COLOUR}.get(level, QUIET_COLOUR))


def probability_mark(probability, level):
    """Show a test probability beside its coloured marker."""
    return StatusMark(f"● {probability:.2g}", test_colour(level))
