"""Present the shared names of project inputs."""

_INPUT_NAMES = {
    "scans": "scans",
    "device positions": "device positions",
    "markers": "cone and sticker observations",
    "overlaps": "ICP overlaps",
    "photogrammetry": "photogrammetry points",
    "photogrammetry_matches": "photo-to-sticker pairs",
    "settings": "registration settings",
    "references": "reference points",
    "photo_objects": "objects for photogrammetry",
    "edge_exclusions": "overlaps left out",
}


def input_name(key):
    """Name an input used by a saved adjustment."""
    return _INPUT_NAMES.get(key, "another input")


def solution_input_names(keys):
    """Name the inputs without exposing their record keys or paths."""
    return ", ".join(dict.fromkeys(map(input_name, keys)))
