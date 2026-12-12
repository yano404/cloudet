"""Default settings for Mark, Register, and Measure."""

# Maximum photogrammetry-to-sticker match distance (mm).
PHOTO_MATCH_MM = 2.0

# Photogrammetry-to-sticker warning distance (mm).
PHOTO_NEAR_MM = 1.5

# Tukey loss scale for ICP (mm).
ICP_ROBUST_K_MM = 0.2

# Radius for estimating ICP normals (mm).
ICP_NORMAL_RADIUS_MM = 5.0

# Minimum informative blocks when proposing use of an overlap.
ICP_MIN_BLOCKS = 10

# Minimum inlier points when proposing use of an overlap.
ICP_MIN_INLIERS = 3000

# Probability threshold for flagging a suspect observation.
SUSPECT_P = 0.01

# Probability threshold for flagging strong disagreement.
STRONG_P = 0.001

# Maximum sticker centre distance from a Mark plane (mm).
CIRCLE_PLANE_MM = 3.0

# Maximum angle between a sticker and Mark plane (degrees).
CIRCLE_PLANE_DEG = 10.0

# Maximum distance between planes treated as one face in Review (mm).
SAME_PLANE_MM = 3.0

# Maximum angle between planes treated as one face in Review (degrees).
SAME_PLANE_DEG = 10.0

# Residual spread above which Review flags a face (µm).
REVIEW_SUSPECT_MAD_UM = 40.0

# Maximum distance of a point from the face plane for band comparison (mm).
REVIEW_BAND_MM = 3.0

# Distance between sticker centres that triggers a warning (mm).
STICKER_CENTRE_WARNING_MM = 0.3

# Maximum distance when routing a pick to the same face (mm).
PICK_SAME_FACE_MM = 3.0

# Maximum angle when routing a pick to the same face (mrad).
PICK_ANGLE_MRAD = 2.0

# Minimum gap between proposed levels (mm).
STEP_GAP_MM = 3.0

# Maximum angle between parallel levels (degrees).
STEP_PARALLEL_DEG = 1.0

# Maximum thickness of one level (mm).
STEP_PLANE_MM = 1.0

# Maximum line spread of a level with undetermined tilt (mm).
STEP_LINE_MM = 2.0

# Side length of the point-cloud cache blocks (mm).
BLOCK_MM = 250.0

# Distance for treating photogrammetry points as coincident (mm).
PHOTO_SAME_POINT_MM = 1e-6

# Distance within which two names can refer to one point (mm).
TWO_NAMES_MM = 1.0

# Radius for finding points shared by two scans (mm).
OVERLAP_RADIUS_MM = 3.0

# Minimum shared points before computing pairwise ICP.
MIN_OVERLAP_POINTS = 3000

# Side length of blocks with correlated ICP errors (mm).
ICP_BLOCK_MM = 100.0

# Shared ICP uncertainty within one block (mm).
ICP_SHARED_SIGMA_MM = 0.05

# Default surface uncertainty for a Review gap (mm).
FACE_GAP_SURFACE_SIGMA_MM = 0.05

# Side length over which Review surface error is correlated (mm).
FACE_GAP_BLOCK_MM = 100.0

# Default surface uncertainty of an unnamed Measure face (mm).
FACE_SIGMA_MM = 0.05

# Largest manually assumed positional uncertainty for a measured face, in mm.
MAX_ASSUMED_FACE_ERROR_MM = 100.0


# Minimum discrepancy in position that needs inspection, in millimetres.
INSPECT_SCAN_OFFSET_MM = 0.1
# Maximum p for a scan's positional difference to need inspection.
INSPECT_SCAN_P = 0.05
# Number of separately affected faces that suggest a registration issue.
INSPECT_SCAN_FACES = 3
# Minimum covered fraction and height (mm) of a connected residual patch.
INSPECT_PATCH_FRACTION = 0.05
INSPECT_PATCH_HEIGHT_MM = 0.05
INSPECT_OPENING_MM = 0.05  # Minimum opening beyond uncertainty for an Inspect split.
MARK_MERGE_OPENING_MM = 0.5  # Minimum opening beyond uncertainty for a Mark Merge confirmation.
