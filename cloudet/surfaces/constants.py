"""Limits for sampling and comparing registered surfaces."""

# Side length of the bins used to compare a face (mm).
GAP_BIN_MM = 5.0

# Maximum deviation from the reference face normal (degrees).
GAP_MAX_ANGLE_DEG = 10.0

# Minimum points for a gap bin median.
GAP_MIN_POINTS = 10

# Default side length of a crop around a face pick (mm).
GAP_CUBE_MM = 1500.0

# Maximum side length of an expanded crop (mm).
GAP_MAX_CUBE_MM = 3000.0

# Maximum points held in face gap crops.
MAX_CACHED_POINTS = 60_000_000

# Maximum reusable points held from block caches.
MAX_BLOCK_CROP_POINTS = 25_000_000

# Reusable analysis crop budgets, based on the former three float32 coordinates and int32 row.
MAX_CACHED_CROP_BYTES = MAX_CACHED_POINTS * 16
MAX_BLOCK_CROP_BYTES = MAX_BLOCK_CROP_POINTS * 16

# Maximum source vertices processed by one crop filter.
CROP_CHUNK_POINTS = 4_000_000

# Analysis filters place float64 rows and keep the working coordinate arrays within a few MiB.
SOURCE_CROP_CHUNK_POINTS = 262_144

# Distance from the crop edge that triggers a range warning (mm).
GAP_EDGE_MM = 10.0

# Largest grid allocated by the dense normal filter (cells).
DENSE_NORMAL_MAX_CELLS = 40_000_000

# Voxel side length used to estimate local normals for a plane (mm).
PLANE_NORMAL_CELL_MM = 10.0

# Minimum local points for estimating the normal of a plane.
PLANE_NORMAL_MIN_POINTS = 20

# Maximum residual when estimating local plane normals (mm).
PLANE_NORMAL_RMS_MM = 0.3

# Minimum display points for considering a face visible.
GAP_SCREEN_MIN = 20

# Padding around a face when counting display points (mm).
GAP_SCREEN_MARGIN_MM = 10.0

# Distance from the seed plane for reading a second scan's pick (mm).
PICK_SLAB_MM = 10.0

# Minimum points for including a scan's plane in the mean.
MEAN_PLANE_MIN_POINTS = 200
