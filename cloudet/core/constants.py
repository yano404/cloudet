"""Defaults and limits used by this package."""

# Maximum residual allowed when fitting a feature in Mark (mm).
FIT_MAX_THRESHOLD_MM = 0.5


# Default surface uncertainty (mm).
DEFAULT_SURFACE_SIGMA_MM = 0.05

# Maximum working rows of coordinates in a plane scatter calculation.
PLANE_SCATTER_CHUNK_POINTS = 262_144


# Angular sectors and radial cells used to measure occupancy of an annulus.
ANNULUS_SECTORS = 24
ANNULUS_RADIAL_CELLS = 4
