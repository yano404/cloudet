"""Identify selections independently of the rows and views displaying them."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OverlapKey:
    """An unordered scan pair and, optionally, the face open in Review."""

    pair: tuple[str, str]
    face: int | None = None
    placement: str = "joint"

    def __post_init__(self):
        object.__setattr__(self, "pair", tuple(sorted(self.pair)))

    def matches(self, pair):
        """Test identity independently of which scan's branch is visible."""
        return self.pair == tuple(sorted(pair))


@dataclass(frozen=True)
class ObservationKey:
    """An observation identified by its persisted use and note key."""

    record: tuple[str, ...]


SelectionKey = OverlapKey | ObservationKey


@dataclass(frozen=True)
class ProjectSelection:
    """The selected items and the current item within that selection."""

    keys: tuple[SelectionKey, ...] = field(default_factory=tuple)
    current: SelectionKey | None = None

    def of_type(self, key_type):
        """Return the selected items of a kind in selection order."""
        return tuple(key for key in self.keys if isinstance(key, key_type))

    def first(self, key_type):
        """Return the current item of a kind, or its first selected item."""
        if isinstance(self.current, key_type):
            return self.current
        return next((key for key in self.keys if isinstance(key, key_type)), None)

    def replace(self, key_types, keys, *, current=None):
        """Replace the items owned by one selector, retaining other selections."""
        kept = tuple(key for key in self.keys if not isinstance(key, key_types))
        selected = tuple(dict.fromkeys(keys))
        if not selected and self.current in kept:
            current = self.current
        elif current not in selected:
            current = next(iter(selected or kept), None)
        return ProjectSelection(kept + selected, current)
