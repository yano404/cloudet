"""Keep the selected position in an ordered list of surfaces along a ray."""

from dataclasses import dataclass, replace
from typing import Generic, TypeVar


Surface = TypeVar("Surface")


@dataclass(frozen=True)
class DepthCandidates(Generic[Surface]):
    """Choose from near to far without changing the list of candidates."""

    layers: tuple[Surface, ...] = ()
    index: int = 0

    def step(self, delta: int):
        """Move toward the requested end, stopping at the nearest bound."""
        index = max(0, min(self.index + delta, len(self.layers) - 1))
        return self if index == self.index else replace(self, index=index)

    @property
    def current(self) -> Surface | None:
        """Return the chosen surface, if the ray has any candidates."""
        return self.layers[self.index] if self.layers else None
