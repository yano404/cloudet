"""Show registered positions together and keep their visibility preferences."""

from collections import Counter
from hashlib import sha256

from cloudet.gui.common.scene_content import CameraFit, SceneContent

from .position_scene import position_marks, position_members, show_position_scene

ALL_POSITIONS = ("all positions",)
OVERVIEW_SCAN_OPACITY = 1.0  # Opaque clouds avoid compositing every point when moving the camera.


class PositionOverview:
    """Keep a project-specific view of positions without editing the project."""

    def __init__(self, window):
        self.window = window
        self._hidden = set()
        self._preference_key = None

    def read_visibility(self):
        """Read the window preference for the open project's positions."""
        root = self.window.project_state.view.root.resolve()
        project = sha256(bytes(root)).hexdigest()
        self._preference_key = f"position-overview/{project}/hidden"
        self._hidden = set(self.window.dockset.settings().value(self._preference_key, [], type=list))

    def is_visible(self, position_id):
        """Whether this position is included in the overview."""
        return position_id not in self._hidden

    def set_visible(self, position_id, visible):
        """Save the position's display preference."""
        if visible:
            self._hidden.discard(position_id)
        else:
            self._hidden.add(position_id)
        preferences = self.window.dockset.settings()
        preferences.setValue(self._preference_key, sorted(self._hidden))
        preferences.sync()

    def show(self, membership, *, fit):
        """Display the included scans and observations in the solution frame."""
        view = self.window.placed_view
        matrices = view.registered()
        scans = self.window.project_state.view.scans
        visible = []
        points = []
        omitted = Counter()
        for position_id in (*(position.id for position in scans.positions), ""):
            if not self.is_visible(position_id):
                continue
            members = position_members(scans, position_id)
            representative, marks, missing = position_marks(membership, scans, position_id, members, matrices)
            omitted.update(missing)
            if representative is None:
                continue
            visible.extend(scan.id for scan in members if scan.id in matrices)
            points.extend(marks)
        show_position_scene(self.window, SceneContent(
            scans=tuple(visible), points=tuple(points), fit=fit, scan_opacity=OVERVIEW_SCAN_OPACITY,
            label="All positions · cones × · stickers ● paired, ○ unpaired",
            retain_scans=frozenset(scan.id for scan in scans if scan.id in matrices),
        ), omitted, preserve_scene=fit is CameraFit.KEEP)
