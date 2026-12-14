"""Default values and saved options for Register and Measure suggestions."""

from dataclasses import dataclass

from cloudet.data.constants import (
    CIRCLE_PLANE_DEG,
    CIRCLE_PLANE_MM,
    INSPECT_PATCH_FRACTION,
    INSPECT_PATCH_HEIGHT_MM,
    INSPECT_SCAN_FACES,
    INSPECT_SCAN_OFFSET_MM,
    INSPECT_SCAN_P,
    INSPECT_OPENING_MM,
    MARK_MERGE_OPENING_MM,
    PHOTO_NEAR_MM,
    PICK_ANGLE_MRAD,
    PICK_SAME_FACE_MM,
    REVIEW_BAND_MM,
    REVIEW_SUSPECT_MAD_UM,
    SAME_PLANE_DEG,
    SAME_PLANE_MM,
    STEP_LINE_MM,
    STEP_PARALLEL_DEG,
    STRONG_P,
    SUSPECT_P,
)
from cloudet.core.constants import STEP_GAP_MM, STEP_PLANE_MM


@dataclass(frozen=True)
class RuleValues:
    photo_near_mm: float = PHOTO_NEAR_MM
    suspect_p: float = SUSPECT_P
    strong_p: float = STRONG_P
    circle_plane_mm: float = CIRCLE_PLANE_MM
    circle_plane_deg: float = CIRCLE_PLANE_DEG
    same_plane_mm: float = SAME_PLANE_MM
    same_plane_deg: float = SAME_PLANE_DEG
    review_band_mm: float = REVIEW_BAND_MM
    review_suspect_mad_um: float = REVIEW_SUSPECT_MAD_UM
    pick_same_face_mm: float = PICK_SAME_FACE_MM
    pick_angle_mrad: float = PICK_ANGLE_MRAD
    inspect_scan_offset_mm: float = INSPECT_SCAN_OFFSET_MM
    inspect_scan_p: float = INSPECT_SCAN_P
    inspect_scan_faces: int = INSPECT_SCAN_FACES
    inspect_patch_fraction: float = INSPECT_PATCH_FRACTION
    inspect_patch_height_mm: float = INSPECT_PATCH_HEIGHT_MM
    inspect_opening_mm: float = INSPECT_OPENING_MM
    mark_merge_opening_mm: float = MARK_MERGE_OPENING_MM
    step_gap_mm: float = STEP_GAP_MM
    step_parallel_deg: float = STEP_PARALLEL_DEG
    step_plane_mm: float = STEP_PLANE_MM
    step_line_mm: float = STEP_LINE_MM

    def test_level(self, p):
        """Classify a test probability using the project’s thresholds."""
        return "strong" if p < self.strong_p else "suspect" if p < self.suspect_p else "ok"
