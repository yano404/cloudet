"""Inputs read by a pending Mark calculation."""

from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class MarkInputs:
    """The opened scan, immutable edit document and parameters used by a request."""

    scan: str | None
    points: object
    document: object
    parameters: tuple

    def __eq__(self, other):
        if not isinstance(other, MarkInputs):
            return NotImplemented
        return (self.scan == other.scan and self.points is other.points and self.document is other.document
                and self.parameters == other.parameters)
