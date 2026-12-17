"""Carry saved sticker decisions through Undo of a saved Mark edit."""

from dataclasses import dataclass, replace
from itertools import chain
from weakref import WeakSet

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.markers import MarkerSet, STICKER_CLASS


@dataclass(eq=False)
class StickerEdit:
    """The observations to carry through a plane edit and its inverse."""

    scan: str
    plane_ids: frozenset
    saved_generation: str | None = None
    inverse_generation: str | None = None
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
        self.restores = []
        self._undone_unpublished = WeakSet()

    def track(self, scan, identities, *, matches_saved=False):
        """Remember which exported observations an edit can replace."""
        edit = StickerEdit(scan, frozenset(identities))
        if matches_saved:
            self._inherit_unsaved(edit)
        self.edits.add(edit)
        return edit

    def _inherit_unsaved(self, edit):
        """Give the command returning the plane to disk its verified Undo input."""
        same_plane = [pending for pending in self.restores
                      if pending.scan == edit.scan and pending.plane_ids == edit.plane_ids]
        inherited = {pending for pending in same_plane if pending.inverse_generation is None}
        if not inherited:
            return
        # Use the earlier export's witness. A later review of the disk rows
        # must still be checked when this command is undone.
        published = MarkerSet(list(same_plane[0].published))
        effective = self._with_restores(published, same_plane)
        edit.before = edit.observations(effective)
        edit.published = edit.observations(published)
        # A plane already saved for export can change the published rows
        # without another plane write. Keep that generation with its witness.
        edit.saved_generation = next((pending.inverse_generation for pending in same_plane
                                      if pending.inverse_generation is not None), None)
        self.restores[:] = [pending for pending in self.restores if pending not in inherited]

    def pending_generation_changed(self, scan, previous, generation):
        """Carry completed writes forward as soon as their pending record is replaced."""
        if previous is None:
            return
        for edit in chain(self.edits, self.restores, self._undone_unpublished):
            if edit.scan != scan:
                continue
            if edit.saved_generation == previous:
                edit.saved_generation = generation
            if edit.inverse_generation == previous:
                edit.inverse_generation = generation

    def planes_saved(self, scan, generation, plane_ids=None):
        """Associate confirmed plane writes with the new generation."""
        for edit in self.edits:
            if edit.scan != scan:
                continue
            affected = plane_ids is None or bool(edit.plane_ids & plane_ids)
            if affected or edit.published is not None:
                edit.saved_generation = generation
            if affected:
                edit.inverse_generation = None
        for edit in self.restores:
            if edit.scan == scan and (plane_ids is None or edit.plane_ids & plane_ids):
                edit.inverse_generation = generation

    def restore(self, edits, markers, apply):
        """Verify every affected scan before restoring their planes together."""
        for edit in edits:
            if edit.published is not None and edit.observations(markers) != edit.published:
                earlier = (pending for pending in self.restores
                           if pending.scan == edit.scan and pending.plane_ids & edit.plane_ids)
                edit.require_published(self._with_restores(markers, earlier))
        apply()
        for edit in edits:
            self.edits.remove(edit)
            if edit.published is not None:
                self.restores.append(edit)
            elif edit.saved_generation is not None:
                self._undone_unpublished.add(edit)

    def redo(self, edit, *, matches_saved=False):
        """Deactivate this command's inverse before testing earlier unsaved ones."""
        if edit not in self.restores:
            self._undone_unpublished.discard(edit)
            redone = self.track(edit.scan, edit.plane_ids, matches_saved=matches_saved)
            if matches_saved and edit.published is None and redone.published is None:
                # The plane is already on disk. Record the observations only
                # if its original pending generation is still being published.
                redone.saved_generation = edit.saved_generation
            return redone
        self.restores.remove(edit)
        if matches_saved:
            self._inherit_unsaved(edit)
        self.edits.add(edit)
        return edit

    def discard_unsaved(self, scans):
        """Drop the inverses of discarded plane edits, keeping those already saved."""
        self.restores[:] = [edit for edit in self.restores if edit.scan not in scans or edit.inverse_generation is not None]

    def preview_previous(self, markers, scans):
        """Include verified pending observations when showing the current editing model."""
        return self._restore_scans(markers, scans, self.restores)

    def previous(self, markers, generations, scans):
        """Include pending observations only if writing their saved plane generation."""
        matching = (edit for edit in self.restores if edit.inverse_generation is not None
                    and generations.get(edit.scan) == edit.inverse_generation)
        return self._restore_scans(markers, scans, matching)

    def _restore_scans(self, markers, scans, pending):
        scans = set(scans)
        restores = [edit for edit in pending if edit.scan in scans]
        actual = MarkerSet() if markers is None else markers
        return self._with_restores(actual, restores) if restores else markers

    def _with_restores(self, actual, restores):
        rows = actual
        for edit in restores:
            if edit.observations(actual) != edit.published:
                edit.require_published(rows)
            restored = [row for row in rows if not edit.includes(row)] + list(edit.before)
            rows = replace(rows, observations=restored)
        return rows

    def published(self, generations, scans, *, saved, effective, after):
        """Record committed observations using the saved and restored views of their inputs."""
        for edit in self.edits:
            if edit.scan not in scans:
                continue
            edit.inverse_generation = None
            if edit.saved_generation is None or generations.get(edit.scan) != edit.saved_generation:
                continue
            if edit.published is None:
                edit.before = edit.observations(effective)
                edit.published = edit.observations(after)
            elif edit.observations(saved) == edit.published:
                edit.published = edit.observations(after)
        for edit in tuple(self.restores):
            if (edit.inverse_generation is not None and edit.scan in scans
                    and edit.inverse_generation == generations.get(edit.scan)):
                edit.inverse_generation = None
                self.restores.remove(edit)
