"""Defaults and limits used by this package."""

# Maximum residual allowed when fitting a feature in Mark (mm).
FIT_MAX_THRESHOLD_MM = 0.5

# Inlier distance for seeding a cylinder fit with RANSAC (mm).
CYLINDER_RANSAC_THRESHOLD_MM = 3.0

# Default surface uncertainty (mm).
DEFAULT_SURFACE_SIGMA_MM = 0.05

# Maximum regions used to estimate a plane's tilt.
DEFAULT_MAX_TILT_REGIONS = 9

# Minimum measured regions supporting a tilt estimate.
MIN_REGIONS_MEASURED = 6


# Maximum working rows of coordinates in a plane scatter calculation.
PLANE_SCATTER_CHUNK_POINTS = 262_144
