"""Names reserved for constructed geometry in the chosen display frame."""

ALIGNED_ORIGIN_ID = "aligned.origin"
ALIGNED_AXIS_IDS = ("aligned.x", "aligned.y", "aligned.z")
ALIGNED_PLANE_IDS = ("aligned.yz", "aligned.zx", "aligned.xy")
ALIGNED_ENTITY_IDS = (ALIGNED_ORIGIN_ID,) + ALIGNED_AXIS_IDS + ALIGNED_PLANE_IDS
ALIGNED_AXIS_LABELS = {
    "aligned.x": "aligned X axis",
    "aligned.y": "aligned Y axis",
    "aligned.z": "aligned Z axis",
}
ALIGNED_LABELS = {
    ALIGNED_ORIGIN_ID: "aligned origin",
    **ALIGNED_AXIS_LABELS,
    "aligned.yz": "aligned YZ plane",
    "aligned.zx": "aligned ZX plane",
    "aligned.xy": "aligned XY plane",
}
ALIGNED_KIND = {
    ALIGNED_ORIGIN_ID: "point",
    "aligned.x": "line",
    "aligned.y": "line",
    "aligned.z": "line",
    "aligned.yz": "plane",
    "aligned.zx": "plane",
    "aligned.xy": "plane",
}
def is_aligned_id(entity_id: str) -> bool:
    """Recognize geometry supplied by the chosen display frame."""
    return str(entity_id) in ALIGNED_KIND
