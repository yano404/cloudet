"""Measure all existing sticker points in the open scan as one edit."""

from cloudet.core.text import counted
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
    candidates = sum(
        1 for plane in planes for circle in plane.entities("circle")
        if "circular_feature" in (circle.get("reasons") or ())
    )
    if not candidates:
        page.window().status(f"{scan}: no sticker marker points are ready to measure.", workspace="mark")
        return
    measured = counted(candidates - len(unmeasurable), "marker point")
    message = f"{scan}: measured {measured}."
    if unmeasurable:
        message += f" No marker point for {', '.join(unmeasurable)}."
    if edits:
        message += f" Updated {counted(len(edits), 'sticker')}. Save the scan to keep the changes."
    else:
        message += " No changes to save from this measurement."
    page.window().status(message, workspace="mark")
