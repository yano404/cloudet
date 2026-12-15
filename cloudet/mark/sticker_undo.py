"""Carry saved sticker decisions through Undo of a saved Mark edit."""

from dataclasses import dataclass, replace
from weakref import WeakSet

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.markers import MarkerSet, STICKER_CLASS


@dataclass(eq=False)
class StickerEdit:
    """The planes and observations replaced by one export."""

    scan: str
    plane_ids: frozenset
    saved_generation: str | None = None
    before: tuple | None = None
    published: tuple | None = None

    def includes(self, row):
        """Check membership in this edit without looking at unrelated observations."""
        return row.kind == STICKER_CLASS and row.scan == self.scan and row.plane_id in self.plane_ids

    def observations(self, markers):
        """Read this edit's rows independently of the file's order."""
        rows = (row for row in markers if self.includes(row))
        return tuple(sorted(rows, key=lambda row: (row.plane_id, row.marker, row.xyz)))

    def require_published(self, markers):
        """Refuse to overwrite any later review of the affected observations."""
        if self.observations(markers) != self.published:
            raise CalculationRefused("The affected stickers changed after export. Their decisions cannot be restored.")


class StickerUndo:
    """Track the exported part of a plane edit until its inverse is saved."""

    def __init__(self):
        self.edits = WeakSet()
        self.restores = {}

    def track(self, scan, identities):
        """Remember which exported observations an edit can replace."""
        edit = StickerEdit(scan, frozenset(identities))
        self.edits.add(edit)
        return edit

    def planes_saved(self, scan, generation):
        """Associate the active edits with the transaction that saved their scan."""
        for edit in self.edits:
            if edit.scan == scan:
                edit.saved_generation = generation
        for edit in self.restores:
            if edit.scan == scan:
                self.restores[edit] = generation

    def restore(self, edits, markers, apply):
        """Verify every affected scan before restoring their planes together."""
        for edit in edits:
            if edit.published is not None and edit.observations(markers) != edit.published:
                earlier = (pending for pending in self.restores if pending.scan == edit.scan)
                edit.require_published(self._with_restores(markers, earlier))
        apply()
        for edit in edits:
            self.edits.remove(edit)
            if edit.published is not None:
                self.restores[edit] = None

    def previous(self, markers, generations, scans):
        """Provide earlier observations only for the inverse being written."""
        scans = set(scans)
        actual = MarkerSet() if markers is None else markers
        restores = [edit for edit, generation in self.restores.items()
                    if generation is not None and edit.scan in scans and generations.get(edit.scan) == generation]
        if not restores:
            return markers, frozenset()
        return self._with_restores(actual, restores), frozenset(row for edit in restores for row in edit.before)

    def _with_restores(self, actual, restores):
        rows = actual
        for edit in restores:
            if edit.observations(actual) != edit.published:
                edit.require_published(rows)
            restored = [row for row in rows if not edit.includes(row)] + list(edit.before)
            rows = replace(rows, observations=restored)
        return rows

    def published(self, generations, scans, before, after):
        """Record the committed observations for each tracked Mark generation."""
        for edit in self.edits:
            if (edit.saved_generation is None or edit.scan not in scans
                    or generations.get(edit.scan) != edit.saved_generation):
                continue
            preceding = edit.observations(before)
            if edit.published is None:
                edit.before = preceding
                edit.published = edit.observations(after)
            elif preceding == edit.published:
                edit.published = edit.observations(after)
        for edit, generation in tuple(self.restores.items()):
            if generation is not None and edit.scan in scans and generation == generations.get(edit.scan):
                del self.restores[edit]
