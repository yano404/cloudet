"""Defaults and limits used by this package."""

# Minimum shared cones for a position whose cones may shift.
MIN_SHARED_CONES_FOR_SHIFT = 6

# Maximum angle between planes in an overlap cell (degrees).
OVERLAP_FACE_DEG = 10.0

# Distance threshold for planes in an overlap cell (mm).
OVERLAP_FACE_MM = 20.0

# Side length of a cell in the overlap face finder (mm).
OVERLAP_CELL_MM = 10.0

# Maximum angle between normals of joined cells (degrees).
OVERLAP_GROW_DEG = 10.0

# Maximum normal spread of one plane (degrees).
OVERLAP_PLANE_DEG = 3.0

# Maximum angular departure from the cylinder-axis condition (degrees).
OVERLAP_CYLINDER_DEG = 3.0

# Minimum extent of a plane split from a curved patch (mm).
OVERLAP_SPLIT_SPAN_MM = 30.0

# Maximum planar residual in an overlap cell (mm).
OVERLAP_PLANAR_RMS_MM = 0.3

# Minimum points for fitting an overlap cell plane.
OVERLAP_MIN_CELL_POINTS = 10

# Minimum fraction of overlap points for naming a face.
OVERLAP_MIN_SHARE = 0.02

# Padding to include points near the selected overlap cells (mm).
RESIDUAL_CROP_PADDING_MM = 5.0

# Minimum number of target points to fit a residual reference plane in a cell.
RESIDUAL_MIN_PLANE_POINTS = 5

# Maximum RMS of a residual reference plane in a cell (mm).
RESIDUAL_PLANE_RMS_MM = 0.3

# Maximum source-point distance for admission under the ICP placement (mm).
RESIDUAL_ADMISSION_MM = 3.0

# Maximum retained separation after placing the source for comparison (mm).
RESIDUAL_COMPARISON_MM = 2.0

# Minimum number of retained distances for a median residual.
RESIDUAL_MIN_COMPARISON_POINTS = 20

# Special warning for a gap measured over fewer bins.
FEW_BINS = 20

# Voxel side length used when estimating cylinder surface normals (mm).
CYLINDER_NORMAL_CELL_MM = 10.0

# Maximum angular deviation from the cylinder's radial direction (degrees).
CYLINDER_NORMAL_TOLERANCE_DEG = 10.0

# Maximum residual when estimating cylinder surface normals (mm).
CYLINDER_NORMAL_RMS_MM = 0.3

# Minimum local points for estimating the normal of a cylinder.
CYLINDER_NORMAL_MIN_POINTS = 5

# Padding around the cylinder's unrolled extent (mm).
CYLINDER_REVIEW_MARGIN_MM = 10.0

# Extra side length for the cylinder crop (mm).
CYLINDER_CROP_PADDING_MM = 100.0

# Minimum fraction of shared matches for a competing match to count as symmetric.
SYMMETRY_SHARE = 0.8

# Default uncertainty of a sticker centre observation for matching (mm).
LLP_POINT_SIGMA_MM = 0.2

# Number of Sobol draws is a power of two to keep the sequence balanced.
REVIEW_POSE_SAMPLE_POWER = 12
# Repeating the same Review uses the same sampled pose errors.
REVIEW_POSE_SAMPLE_SEED = 0
# Bound the number of simultaneous sample heights in the median calculation.
REVIEW_SAMPLE_BATCH_VALUES = 1_000_000
