"""Defaults and limits used by this package."""

# Maximum distance of a seed point from the stickers' plane (mm).
SEED_BAND_MM = 3.0

# Depth read on either side of the stickers' plane (mm).
SLAB_MM = 10.0

# Padding around the extent of the stickers on a candidate face (mm).
MARGIN_MM = 300.0

# Maximum angle between candidate and sticker face normals (degrees).
SAME_FACE_DEG = 10.0

# Minimum seed points in the ring around a sticker.
MIN_RING_POINTS = 20

# Minimum display points for reading a scan for a candidate sticker face.
SCREEN_MIN = 20

# Distance beyond which a pick point is off its face (mm).
PICK_OFF_MM = 1.0

# Side length of cells checked for pick offsets (mm).
PICK_CELL_MM = 20.0

# Distance beyond which a cell is off its pick face (mm).
PICK_CELL_OFF_MM = 0.5

# Minimum points for a plane pick.
MIN_PICK_POINTS = 10

# Default surface uncertainty of a named face (mm).
DEFAULT_FACE_SIGMA_MM = 0.085

# Default sticker thickness (mm).
DEFAULT_THICKNESS_MM = 0.285

# Default sticker thickness uncertainty (mm).
DEFAULT_THICKNESS_SIGMA_MM = 0.02

# Maximum angle between planes merged into a measured face (degrees).
MAX_MERGE_ANGLE_DEG = 2.0
