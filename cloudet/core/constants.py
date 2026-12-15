"""Defaults, limits and unit scales used by this package."""

from math import radians

# Maximum residual allowed when fitting a feature in Mark (mm).
FIT_MAX_THRESHOLD_MM = 0.5


# Default surface uncertainty (mm).
DEFAULT_SURFACE_SIGMA_MM = 0.05

# Convert a median absolute deviation to standard deviation for Gaussian errors.
GAUSSIAN_MAD_SCALE = 1.4826

# Maximum working rows of coordinates in a plane scatter calculation.
PLANE_SCATTER_CHUNK_POINTS = 262_144

# Cosine at which a plane basis uses y in place of x as its reference axis.
PLANE_BASIS_SWITCH_COSINE = 0.9

# Minimum inliers for projecting the connectivity grid on the GPU.
GPU_CONNECTIVITY_MIN_POINTS = 1_000

# Minimum alignment of successive plane normals to consider the fit stable.
PICK_SETTLED_NORMAL_COSINE = 0.999995

# Stop growing a stable plane when the next radius adds fewer than five percent.
PICK_MIN_CANDIDATE_GROWTH_RATIO = 1.05

# Tolerance for comparing the current search radius with its limit (mm).
PICK_RADIUS_COMPARISON_MM = 1e-12

# Use integer draws when a plane fit needs less than one eighth of its candidates.
SPARSE_SAMPLE_RATIO = 8

# A dense byte mask is faster near this density, up to a bound on working memory.
DENSE_SAMPLE_MARKS_PER_POINT = 64
MAX_DENSE_SAMPLE_MARKS = 16_000_000

# Minimum extra draws when a sparse sample is almost complete.
SPARSE_SAMPLE_DRAW_MARGIN = 1_024


# Angular sectors and radial cells used to measure occupancy of an annulus.
ANNULUS_SECTORS = 24
ANNULUS_RADIAL_CELLS = 4

# Presentation scales for geometry computed in millimetres, radians or degrees.
MICROMETRES_PER_MILLIMETRE = 1_000
MICRORADIANS_PER_RADIAN = 1_000_000
MICRORADIANS_PER_MILLIRADIAN = 1_000
MICRORADIANS_PER_DEGREE = radians(1) * MICRORADIANS_PER_RADIAN

MAX_SURFACE_MAP_BINS = 1024  # Maximum dense display cells along one surface axis.

# Minimum gap between proposed levels (mm).
STEP_GAP_MM = 3.0

# Maximum thickness of one level (mm).
STEP_PLANE_MM = 1.0
