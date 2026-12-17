"""Adopt Mark plane changes into the project's Undo stack."""

from dataclasses import dataclass
from functools import partial

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.mark.plane_revision import DiscardedPlaneEdits, plane_revisions


@dataclass(frozen=True)
class _MarkEditStart:
    model: object
    scans: dict
    boundary: object


class MarkUndo:
    """Restore edited planes and the sticker decisions saved with them."""

    def __init__(self, window):
        self.window = window
        self._boundary = object()

    @property
    def model(self):
        """Identify the Mark session currently owned by the window."""
        return self.window.project_state.mark

    def before(self):
        """Read the current edit state without copying point arrays."""
        model = self.model
        return None if model is None else _MarkEditStart(model, model.edited_scans(), self._boundary)

    def discard_edits(self):
        """Restore saved planes and invalidate the edit currently being collected."""
        model = self.model
        saved = {scan: dict(model.doc(scan).disk) for scan in model.dirty_sids()}
        with model.transaction():
            dropped = model.discard_all()
            if (page := self.window.mark_page) is not None:
                page.sticker_recording.undo.discard_unsaved(dropped)
            self._boundary = object()
        return DiscardedPlaneEdits(saved, model.load_planes_for_edit)

    def record_plane_edit(self, start, *, title=None):
        """Record only geometry changes within the same open Mark session."""
        if (start is None or self.model is not start.model or start.boundary is not self._boundary
                or self.window.mark_page is None):
            return
        revisions = plane_revisions(start.scans, self.model.edited_scans())
        if revisions:
            page = self.window.mark_page
            changes = {}
            for revision in revisions:
                changed = self.model.doc(revision.scan).changed_plane_ids()
                for identity in sorted(revision.plane_ids):
                    changes[revision.scan, identity] = page.sticker_recording.undo.track(
                        revision.scan, (identity,), matches_saved=identity not in changed,
                    )
            action = partial(self._restore_plane_edit, self.model, page, revisions, changes)
            self.window.edit_history.record_memory(title or _edit_label(revisions), action, revisions)
            if any(edit.published is not None for edit in changes.values()):
                page.stickers.refresh_marker_rows()

    def _restore_plane_edit(self, model, page, revisions, changes, *, undo):
        if self.model is not model:
            raise CalculationRefused("The Mark editing session was closed.")

        def apply():
            for revision in revisions:
                self._carry_refit_region(page, revision, undo=undo)
                revision.restore(model, undo=undo)

        with model.transaction():
            if undo:
                page.sticker_recording.restore_edits(tuple(changes.values()), apply)
            else:
                apply()
                dirty_planes = {revision.scan: model.doc(revision.scan).changed_plane_ids() for revision in revisions}
                for (scan, identity), edit in changes.items():
                    changes[scan, identity] = page.sticker_recording.undo.redo(
                        edit, matches_saved=identity not in dirty_planes[scan],
                    )
        if self.window.workspace != "mark":
            page.stickers.save_all_scans()

    def _carry_refit_region(self, page, revision, *, undo):
        if self.window.workspace != "mark" or revision.scan != self.model.open_sid:
            return
        identity = page.edits.active_plane_id
        before, after = revision.before.get(identity), revision.after.get(identity)
        if before is None or after is None:
            return
        previous_fit, refitted = before.entity("plane", 0), after.entity("plane", 0)
        if (previous_fit is not None and refitted is not None and previous_fit is not refitted
                and "selection_refit" in refitted.get("reasons", ())):
            page.edits.aux(previous_fit if undo else refitted)["uv_rect"] = page.face.region_bounds


def _edit_label(revisions):
    deleted = any(revision.before.keys() - revision.after.keys() for revision in revisions)
    added = any(revision.after.keys() - revision.before.keys() for revision in revisions)
    if deleted:
        return "Merge planes" if added else "Delete planes"
    if added:
        return "Add plane"
    if any(revision.before[identity].name != revision.after[identity].name
           for revision in revisions for identity in revision.plane_ids):
        return "Rename plane"
    return "Edit plane"
