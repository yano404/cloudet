"""Project the object catalogue and its display detail into tree entries."""

from collections import Counter
from dataclasses import dataclass, field, replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush

from cloudet.data.object_faces import SourceIdentity
from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.record_items import SORT_ROLE, RecordCell
from cloudet.gui.project_selection import FaceInputKey, FaceKey, ObjectKey


@dataclass(frozen=True)
class CatalogueNote:
    """The value and explanation shown beside a catalogue item."""

    text: str | int = ""
    tooltip: str = ""
    colour: object = None
    sort_value: int | float | str | None = None

    def for_role(self, role):
        """Return the display, tooltip, colour or native sort value."""
        if role == Qt.ForegroundRole and self.colour is not None:
            return QBrush(self.colour)
        return {
            Qt.DisplayRole: self.text,
            Qt.ToolTipRole: self.tooltip,
            SORT_ROLE: self.text if self.sort_value is None else self.sort_value,
        }.get(role)


@dataclass(frozen=True)
class RegisteredRow:
    """The measurement details shown with one registration catalogue row."""

    identity: object
    selection: object
    record: tuple | None
    name: CatalogueNote
    detail: CatalogueNote = CatalogueNote()
    scan_colour: str | None = None
    children: tuple["RegisteredRow", ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class RuleRow:
    """The draft rule fields attached to a saved object or an unsaved proposal."""

    identity: object
    key: int
    values: tuple
    colours: tuple
    children: tuple["RuleRow", ...] = field(default=(), compare=False)
    order: int = 0


@dataclass(frozen=True)
class CatalogueCells:
    """Cells supplied by a workspace, with None preserving the catalogue cell."""

    identity: object
    cells: tuple[RecordCell | None, ...]
    children: tuple["CatalogueCells", ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class CatalogueEntry:
    """One tree entry with its stable identity and attached display detail."""

    key: object
    name: str | None
    colour: str | None = None
    children: tuple = ()
    registration: RegisteredRow | None = None
    selection: object = None
    rule: RuleRow | None = None
    construction: CatalogueCells | None = None


@dataclass(frozen=True)
class _RepeatedRow:
    """Distinguish two visible rows that refer to the same saved record."""

    key: object
    occurrence: int


def identify_repeated_entries(entries):
    """Give separate visible rows distinct keys while keeping their shared selection."""
    occurrences = Counter()

    def identify(entry):
        ordinal = occurrences[entry.key]
        occurrences[entry.key] += 1
        children = tuple(identify(child) for child in entry.children)
        if ordinal:
            return replace(entry, key=_RepeatedRow(entry.key, ordinal), selection=entry.key, children=children)
        return replace(entry, children=children)

    return tuple(identify(entry) for entry in entries)


def ordered_rule_rows(rows):
    """Attach the editable Name rules positions to their branch rows."""
    return tuple(replace(row, order=index, children=ordered_rule_rows(row.children)) for index, row in enumerate(rows))


def catalogue_entries(objects, scan_colour, source_order):
    """Build the saved object, face and source rows in their display order."""
    identities = tuple(owner.id for owner in objects.objects)
    entries = []
    for scope in objects.scopes(include_empty=True):
        identity = scope.identity
        colour = object_colour(identity, identities) if identity is not None else None
        children = tuple(_face_entry(face, scan_colour, source_order) for face in scope.faces)
        entries.append(CatalogueEntry(ObjectKey(identity), scope.name, colour, children))
    return tuple(entries)


def _face_entry(face, scan_colour, source_order):
    ordered_sources = sorted(face.sources, key=lambda source: source_order(source.scan, source.label()))
    sources = tuple(
        CatalogueEntry(
            FaceInputKey(face.id, SourceIdentity.attached(source)),
            source.label(),
            scan_colour(source.scan) if source.scan is not None else None,
        )
        for source in ordered_sources
    )
    if face.photo:
        sources += (CatalogueEntry(FaceInputKey(face.id), f"photogrammetry · {len(face.photo)} points"),)
    return CatalogueEntry(FaceKey(face.id), face.name, children=sources)


def extend_catalogue_entries(entries, rows, by_id, field_name):
    """Place evidence in matching catalogue rows and append its additional branches."""
    display = []
    for entry in entries:
        row = by_id.get(entry.key)
        children = extend_catalogue_entries(entry.children, row.children if row else (), by_id, field_name)
        display.append(replace(entry, children=children, **{field_name: row}))
    display.extend(
        _presentation_only(row, field_name) for row in rows if not isinstance(row.identity, (ObjectKey, FaceKey))
    )
    return tuple(display)


def _presentation_only(row, field_name):
    children = tuple(_presentation_only(child, field_name) for child in row.children)
    return CatalogueEntry(row.identity, None, children=children, **{field_name: row})
