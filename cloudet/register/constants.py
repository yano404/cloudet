"""Defaults and limits used by this package."""

# Half-width of the region displayed around a Registration marker (mm).
FOCUS_HALF_MM = 80.0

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
# Maximum source vertices processed by one crop filter.
CROP_CHUNK_POINTS = 4_000_000

# Distance from the crop edge that triggers a range warning (mm).
GAP_EDGE_MM = 10.0

# Distance from a section line for selecting points (mm).
SECTION_BAND_MM = 1.0

# Moving median window along a section (mm).
SECTION_SMOOTH_MM = 5.0

# Maximum plotted points per scan in the zoomed face view.
GAP_SHOWN_POINTS = 300_000

# Special warning for a gap measured over fewer bins.
FEW_BINS = 20

# Height magnifications available in the Review zoomed view.
ZOOMS = (10, 30, 100, 300, 1000)

# Available spacings of Review's height grid (µm).
PLANE_STEPS_UM = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0)

# Largest grid allocated by the dense normal filter (cells).
DENSE_NORMAL_MAX_CELLS = 40_000_000

# Voxel side length used to estimate local normals for a plane (mm).
PLANE_NORMAL_CELL_MM = 10.0

# Minimum local points for estimating the normal of a plane.
PLANE_NORMAL_MIN_POINTS = 20

# Maximum residual when estimating local plane normals (mm).
PLANE_NORMAL_RMS_MM = 0.3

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

# Minimum display points for considering a face visible.
GAP_SCREEN_MIN = 20

# Padding around a face when counting display points (mm).
GAP_SCREEN_MARGIN_MM = 10.0

# Distance from the seed plane for reading a second scan's pick (mm).
PICK_SLAB_MM = 10.0

# Minimum points for including a scan's plane in the mean.
MEAN_PLANE_MIN_POINTS = 200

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
