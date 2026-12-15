"""Keep the edited planes that a Mark command can restore."""

from dataclasses import dataclass, field

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.cloud_identity import CloudSource


@dataclass(frozen=True)
class PlaneRevision:
    """The editable values of one scan that changed within an action."""

    scan: str
    before: dict
    after: dict
    before_view: object
    after_view: object
    point_source: CloudSource | None
    _reopened_after: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def plane_ids(self):
        """Identify exactly the affected planes, including added and deleted ones."""
        return self.before.keys() | self.after.keys()

    def restore(self, model, *, undo):
        """Restore one side, leaving independent planes and the saved version intact."""
        if self.point_source is not None and not self.point_source.matches_point_file():
            raise CalculationRefused(f"{self.scan}: the scan points changed after they were opened.")
        model.check_point_source(self.scan)
        source, target = (self.after, self.before) if undo else (self.before, self.after)
        existing = {plane.id: plane.digest for plane in model.load_planes_for_edit(self.scan)
                    if plane.id in self.plane_ids}
        if existing.keys() != source.keys() or any(
            existing[identity] != plane.digest and (not undo or existing[identity] != self._reopened_after.get(identity))
            for identity, plane in source.items()
        ):
            raise CalculationRefused("A plane affected by this edit has changed.")
        view = self.before_view if undo else self.after_view
        with model.transaction():
            model.replace_planes(source, target.values(), sid=self.scan)
            model.set_hidden(target.keys() - view.hidden, False, sid=self.scan)
            model.set_hidden(target.keys() & view.hidden, True, sid=self.scan)
            available = {plane.id for plane in model.planes(self.scan)}
            model.select_planes(view.selected_planes & available, view.active_plane_id, sid=self.scan)

    def adopt_reopened_after(self, versions):
        """Accept the storage form of the same saved planes after reopening them."""
        self._reopened_after.update(versions)


class DiscardedPlaneEdits:
    """Identify commands that still match the restored, saved planes."""

    def __init__(self, saved, load_planes):
        self._saved = saved
        self._load_planes = load_planes
        self._reopened = {}

    def keeps(self, revisions, *, applied):
        """Walk applied commands backward from disk, dropping redos on discarded scans."""
        affected = tuple(revision for revision in revisions if revision.scan in self._saved)
        if not affected:
            return True
        if not applied or any(not self._matches_saved(revision) for revision in affected):
            return False
        for revision in affected:
            planes = self._saved[revision.scan]
            reopened = self._reopened_planes(revision.scan)
            revision.adopt_reopened_after({identity: reopened.pop(identity) for identity in revision.after
                                           if identity in reopened})
            for identity in revision.plane_ids:
                planes.pop(identity, None)
            planes.update((identity, plane.digest) for identity, plane in revision.before.items())
        return True

    def _reopened_planes(self, scan):
        if scan not in self._reopened:
            self._reopened[scan] = {plane.id: plane.digest for plane in self._load_planes(scan)}
        return self._reopened[scan]

    def _matches_saved(self, revision):
        planes = self._saved[revision.scan]
        return {identity: planes[identity] for identity in revision.plane_ids if identity in planes} == {
            identity: plane.digest for identity, plane in revision.after.items()
        }


def plane_revisions(before, after):
    """Collect the affected planes without treating a view or scan change as an edit."""
    revisions = []
    for scan in sorted(before.keys() & after.keys()):
        previous = {plane.id: plane for plane in before[scan].planes}
        current = {plane.id: plane for plane in after[scan].planes}
        edited = {identity for identity in previous.keys() & current.keys()
                  if previous[identity] is not current[identity] and previous[identity].digest != current[identity].digest}
        affected = (previous.keys() ^ current.keys()) | edited
        if affected:
            revisions.append(PlaneRevision(
                scan, {key: previous[key] for key in sorted(affected & previous.keys())},
                {key: current[key] for key in sorted(affected & current.keys())}, before[scan].view, after[scan].view,
                after[scan].point_source or before[scan].point_source,
            ))
    return tuple(revisions)
