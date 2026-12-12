"""Show stickers of the same name within their scan and point at one to rename it."""

from collections import defaultdict
from functools import partial
from itertools import combinations

import numpy as np

from cloudet.gui.common.object_dialogs import ask_text
from cloudet.gui.common.scene_content import LabelledPoint, PickTarget, Stroke
from cloudet.gui.mark.sticker_geometry import sticker_ring


DUPLICATE_COLOUR = "#ae2a21"
DUPLICATE_RING_SAMPLES = 72
DUPLICATE_RING_WIDTH = 3.0
DUPLICATE_JOIN_WIDTH = 2.0
# Leave a margin around both physical rings when fitting the camera (mm).
DUPLICATE_VIEW_MARGIN = 1.3
DUPLICATE_VIEW_MIN_HALF_MM = 24.0


class DuplicateStickers:
    """Connect a warning to the measured stickers that the user can distinguish in 3D."""

    def __init__(self, page):
        self.page = page
        self._groups = {}
        self._focussed_scan = None
        self._cached = None

    def refresh(self, rows):
        """Group duplicate names only within each individual scan."""
        candidates = defaultdict(list)
        for row in rows:
            name = row.export_name or (row.name if not row.name_auto else None)
            if name and row.center is not None and row.circle_key is not None:
                candidates[row.scan, name].append(row)
        groups = {key: tuple(values) for key, values in candidates.items() if len(values) > 1}
        self._groups = groups
        self._cached = None
        self.update_warning()

    def update_warning(self):
        """Keep a direct link to show duplicate names in every workspace."""
        status = self.page.window().status_line
        if not self._groups:
            status.set_action(None)
            return
        here = self.page.state.open_scan
        first = next((key for key in self._groups if key[0] == here), next(iter(self._groups)))
        group = self._groups[first]
        scan, name = first
        caption = f"{len(group)} stickers named {name} in {scan}"
        action = partial(self.page.window().guard, self.show)
        status.set_action(caption, action, tooltip="Show the stickers in 3D. Click one of the red rings to rename it.")

    def show(self):
        """Open the scan that contains the warning and bring its rings into view."""
        if not self._groups:
            return
        window = self.page.window()
        window.set_workspace("mark")
        if window.workspace != "mark":
            return
        here = self.page.state.open_scan
        scan = here if any(key[0] == here for key in self._groups) else next(iter(self._groups))[0]
        if scan == here:
            self._focus(scan)
        else:
            self.page.scans.open_scan(scan, lambda: self._focus(scan))

    def _focus(self, scan):
        points = [row.center for key, group in self._groups.items() if key[0] == scan for row in group]
        if not points:
            return
        self._focussed_scan = scan
        self._cached = None
        self.page.publish_view()
        coordinates = np.asarray(points)
        low, high = coordinates.min(axis=0), coordinates.max(axis=0)
        half_extent = max(float((high - low).max()) * DUPLICATE_VIEW_MARGIN / 2, DUPLICATE_VIEW_MIN_HALF_MM)
        self.page.window().view3d.focus_at((low + high) / 2, half_extent=half_extent)

    def scene(self):
        """Return the red rings, their distances, and their exact selection keys."""
        scan = self._focussed_scan
        model = self.page.window().project_state.mark
        if scan is None or model is None or scan != self.page.state.open_scan or scan != model.open_sid:
            return (), (), ()
        if self._cached is None:
            self._cached = self._draw_groups()
        return self._cached

    def _draw_groups(self):
        labels, strokes, targets = [], [], []
        model = self.page.window().project_state.mark
        for (scan, name), group in self._groups.items():
            if scan != self._focussed_scan:
                continue
            for row in group:
                try:
                    entry = model.plane(row.plane_id).entity("circle", row.circle_index)
                except KeyError:
                    continue
                ring = sticker_ring(entry, DUPLICATE_RING_SAMPLES) if entry is not None else None
                if ring is not None:
                    _, points = ring
                    strokes.append(Stroke(row.circle_key, points, DUPLICATE_COLOUR, DUPLICATE_RING_WIDTH,
                                          front=True, closed=True))
                    targets.append(PickTarget(row.circle_key, np.vstack((points, points[0])), connected=True,
                                              filled=True, priority=0, tooltip=f"Rename {name}"))
            for first, second in combinations(group, 2):
                key = first.circle_key, second.circle_key
                line = np.asarray((first.center, second.center))
                length = np.linalg.norm(line[1] - line[0])
                strokes.append(Stroke(key, line, DUPLICATE_COLOUR, DUPLICATE_JOIN_WIDTH, front=True, dashed=True))
                labels.append(LabelledPoint(key, line.mean(axis=0), DUPLICATE_COLOUR, f"{name} · {length:.0f} mm",
                                            symbol="label", front=True, label_offset=(4, 7)))
        return tuple(strokes), tuple(labels), tuple(targets)

    def rename(self, key):
        """Rename the indicated ring through the existing marker-name edit."""
        row = next((item for group in self._groups.values() for item in group if item.circle_key == key), None)
        if row is None or row.scan != self.page.state.open_scan:
            return
        name = ask_text(self.page.window(), "Rename sticker", "Sticker name", row.name or row.export_name or "")
        if name is not None and name.strip():
            self.page.browser.plane_tree.edits.rename_circle(name, row.plane_id, row.circle_index)
