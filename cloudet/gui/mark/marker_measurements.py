"""Measure all existing sticker points in the open scan as one edit."""

from cloudet.gui.common.errors import UserError
from cloudet.mark.stickers import measure_scan_markers


def measure_points(host, refresh):
    """Calculate from the captured scan and apply its changed markers together."""
    scan = host.state.open_scan
    points = host.state.full_points
    if scan is None or not len(points):
        raise UserError("open a scan (with its cloud) first")
    groups = host.window().project_state.mark.groups()
    features = host.state.settings.features
    edits, unmeasurable = yield lambda: measure_scan_markers(groups, points, features)
    if edits:
        with host.window().project_state.mark.transaction():
            for group_id, index, changes in edits:
                host.edits.edit_entity(group_id, "circle", index, **changes)
        refresh()
    count = sum(
        1 for group in host.window().project_state.mark.groups() for circle in group.entities("circle")
        if "circular_feature" in (circle.get("reasons") or ())
    )
    message = f"{scan}: measured {count} marker point(s), {len(edits)} changed (save the scan to keep them)"
    if unmeasurable:
        message += f"; no marker point for {', '.join(unmeasurable)} (see the Markers table)"
    host.window().status(message, workspace="mark")
