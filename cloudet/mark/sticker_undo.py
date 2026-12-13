"""Carry saved sticker decisions through Undo of a saved Mark edit."""

from dataclasses import dataclass

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.markers import MarkerSet, STICKER_CLASS


@dataclass(eq=False)
class StickerEdit:
    """The planes and observations replaced by one export."""

    scan: str
    plane_ids: frozenset
    merged_id: int
    merged_digest: str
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
            raise CalculationRefused("The merged stickers were changed after export. Their decisions cannot be restored.")


class StickerUndo:
    """Track the exported part of a plane edit until its inverse is saved."""

    def __init__(self):
        self.edits = []
        self.restores = {}

    def track(self, scan, originals, merged):
        """Remember which exported observations an edit can replace."""
        edit = StickerEdit(scan, frozenset(plane.id for plane in originals), merged.id, merged.digest)
        self.edits.append(edit)
        return edit

    def planes_saved(self, model, scan, generation):
        """Associate each eligible edit with the matching on-disk Mark save."""
        saved = {plane.id: plane.digest for plane in model.planes(scan)}
        for edit in self.edits:
            if edit.scan == scan and edit.published is None:
                edit.saved_generation = generation if saved.get(edit.merged_id) == edit.merged_digest else None
        for edit in self.restores:
            if edit.scan == scan:
                self.restores[edit] = generation

    def restore(self, edit, markers, apply):
        """Restore the planes and queue the decisions for their next export."""
        if edit.published is not None:
            edit.require_published(markers)
        apply()
        self.edits.remove(edit)
        if edit.published is not None:
            self.restores[edit] = None

    def previous(self, markers, generations, scans):
        """Provide earlier observations only for the inverse being written."""
        scans = set(scans)
        actual = markers or MarkerSet()
        restores = [edit for edit, generation in self.restores.items()
                    if generation is not None and edit.scan in scans and generations.get(edit.scan) == generation]
        if not restores:
            return markers, False
        rows = list(actual.observations)
        for edit in restores:
            edit.require_published(actual)
            rows = [row for row in rows if not edit.includes(row)] + list(edit.before)
        return MarkerSet(rows, sigma_mm=actual.sigma_mm), True

    def published(self, generations, scans, before, after):
        """Record the committed observations for each tracked Mark generation."""
        for edit in self.edits:
            if (edit.published is None and edit.saved_generation is not None and edit.scan in scans
                    and generations.get(edit.scan) == edit.saved_generation):
                edit.before = edit.observations(before)
                edit.published = edit.observations(after)
        for edit, generation in tuple(self.restores.items()):
            if generation is not None and edit.scan in scans and generation == generations.get(edit.scan):
                del self.restores[edit]
