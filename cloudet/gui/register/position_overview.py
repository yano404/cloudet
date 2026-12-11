"""Show registered positions together in the solution frame."""

from collections import Counter

from cloudet.gui.common.scene_content import CameraFit, SceneContent

from .position_scene import position_marks, position_members, show_position_scene

ALL_POSITIONS = ("all positions",)
OVERVIEW_SCAN_OPACITY = 1.0  # Opaque clouds avoid compositing every point when moving the camera.


class PositionOverview:
    """Build the scene of visible positions and their reference points."""

    def __init__(self, window):
        self.window = window

    def show(self, membership, *, fit):
        """Display the included scans and observations in the solution frame."""
        view = self.window.placed_view
        matrices = view.registered()
        scans = self.window.project_state.view.scans
        visible = []
        points = []
        omitted = Counter()
        for position_id in (*(position.id for position in scans.positions), ""):
            if not self.window.position_visibility.includes(position_id):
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
