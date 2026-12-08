"""Default values and saved options for Register and Measure suggestions."""

from dataclasses import dataclass

PHOTO_MATCH_MM = 2.0
PHOTO_NEAR_MM = 1.5
ICP_ROBUST_K_MM = 0.2
ICP_NORMAL_RADIUS_MM = 5.0
ICP_MIN_BLOCKS = 10
ICP_MIN_INLIERS = 3000
SUSPECT_P = 0.01
STRONG_P = 0.001
CIRCLE_PLANE_MM = 3.0
CIRCLE_PLANE_DEG = 10.0
SAME_PLANE_MM = 3.0
SAME_PLANE_DEG = 10.0
REVIEW_SUSPECT_MAD_UM = 40.0
STICKER_CENTRE_WARNING_MM = 0.3
PICK_SAME_FACE_MM = 3.0
PICK_ANGLE_MRAD = 2.0
STEP_GAP_MM = 3.0
STEP_PARALLEL_DEG = 1.0
STEP_PLANE_MM = 1.0
STEP_LINE_MM = 2.0


@dataclass(frozen=True)
class RuleValues:
    photo_near_mm: float = PHOTO_NEAR_MM
    suspect_p: float = SUSPECT_P
    strong_p: float = STRONG_P
    circle_plane_mm: float = CIRCLE_PLANE_MM
    circle_plane_deg: float = CIRCLE_PLANE_DEG
    same_plane_mm: float = SAME_PLANE_MM
    same_plane_deg: float = SAME_PLANE_DEG
    review_suspect_mad_um: float = REVIEW_SUSPECT_MAD_UM
    pick_same_face_mm: float = PICK_SAME_FACE_MM
    pick_angle_mrad: float = PICK_ANGLE_MRAD
    step_gap_mm: float = STEP_GAP_MM
    step_parallel_deg: float = STEP_PARALLEL_DEG
    step_plane_mm: float = STEP_PLANE_MM
    step_line_mm: float = STEP_LINE_MM

    def test_level(self, p):
        return "strong" if p < self.strong_p else "suspect" if p < self.suspect_p else "ok"
