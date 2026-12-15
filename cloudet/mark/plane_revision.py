"""Keep the edited planes that a Mark command can restore."""

from dataclasses import dataclass

from cloudet.core.calculation_errors import CalculationRefused


@dataclass(frozen=True)
class PlaneRevision:
    """The editable values of one scan that changed within an action."""

    scan: str
    before: dict
    after: dict
    before_view: object
    after_view: object

    @property
    def plane_ids(self):
        """Identify exactly the affected planes, including added and deleted ones."""
        return self.before.keys() | self.after.keys()

    def restore(self, model, *, undo):
        """Restore one side, leaving independent planes and the saved version intact."""
        model.check_point_source(self.scan)
        source, target = (self.after, self.before) if undo else (self.before, self.after)
        existing = {plane.id: plane.digest for plane in model.planes(self.scan) if plane.id in self.plane_ids}
        if existing != {identity: plane.digest for identity, plane in source.items()}:
            raise CalculationRefused("A plane affected by this edit has changed.")
        view = self.before_view if undo else self.after_view
        with model.transaction():
            model.replace_planes(source, target.values(), sid=self.scan)
            model.set_hidden(target.keys() - view.hidden, False, sid=self.scan)
            model.set_hidden(target.keys() & view.hidden, True, sid=self.scan)
            available = {plane.id for plane in model.planes(self.scan)}
            model.select_planes(view.selected_planes & available, view.active_plane_id, sid=self.scan)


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
            ))
    return tuple(revisions)
