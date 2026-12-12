"""Choose stable display colours for scans and measured objects."""

from zlib import crc32


# Alternate contrasting hues and lightness in catalogue order.
SCAN_PALETTE = (
    "#bcbd22", "#3182bd", "#d62728", "#1f77b4", "#ff7f0e", "#393b79", "#31a354", "#843c39",
    "#17becf", "#e377c2", "#637939", "#9467bd", "#e6550d", "#7b4173", "#2ca02c", "#8c564b",
)


# Object regions use their own hues against a neutral scan cloud.
OBJECT_PALETTE = (
    "#2463a0", "#a84d12", "#27754f", "#824b98", "#bd3a58", "#23777b",
    "#9b741e", "#485da0", "#893827", "#379775", "#754e93", "#356e84",
)


def scan_colour(scan: str, scan_ids) -> str:
    """Pick the same display colour for a scan in the window and exported plots."""
    return _colour(scan, scan_ids, SCAN_PALETTE)


def object_colour(identity, object_ids):
    """Colour a measured region by its owner in the project catalogue."""
    return _colour(identity, object_ids, OBJECT_PALETTE)


def _colour(identity, ordered_ids, palette):
    identifiers = tuple(ordered_ids)
    index = identifiers.index(identity) if identity in identifiers else crc32(identity.encode())
    return palette[index % len(palette)]
