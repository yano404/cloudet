"""Measure all existing sticker points in the open scan as one edit."""

from cloudet.gui.common.errors import UserError
from cloudet.mark.stickers import measure_scan_markers


def measure_points(page, refresh):
    """Calculate from the captured scan and apply its changed markers together."""
    scan = page.state.open_scan
    points = page.state.full_points
    if scan is None or not len(points):
        raise UserError("open a scan (with its cloud) first")
    planes = page.window().project_state.mark.planes()
    features = page.state.settings.features
    edits, unmeasurable = yield lambda: measure_scan_markers(planes, points, features)
    if edits:
        with page.window().project_state.mark.transaction():
            for plane_id, index, changes in edits:
                page.edits.edit_entity(plane_id, "circle", index, **changes)
        refresh()
    count = sum(
        1 for plane in page.window().project_state.mark.planes() for circle in plane.entities("circle")
        if "circular_feature" in (circle.get("reasons") or ())
    )
    message = f"{scan}: measured {count} marker point(s), {len(edits)} changed (save the scan to keep them)"
    if unmeasurable:
        message += f"; no marker point for {', '.join(unmeasurable)} (see the Markers table)"
    page.window().status(message, workspace="mark")
