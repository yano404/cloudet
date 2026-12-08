"""Defaults and limits used by this package."""

# Maximum distance for merging sticker centres (mm).
MATCH_MM = 3.0

# Maximum movement of a sticker centre after fitting its rim (mm).
RIM_MAX_MOVE_MM = 1.0

# Scan-line spacing above which sticker evidence is sparse (mm).
SPARSE_LINES_MM = 0.8

# Distance for treating sticker detections as coincident (mm).
SAME_POINT_MM = 1e-6

# Minimum sticker dot points before reporting sparse evidence.
FEW_DOT_POINTS = 30

# Maximum number of group points prepared synchronously for display.
SYNC_GROUP_DISPLAY_POINTS = 250_000
