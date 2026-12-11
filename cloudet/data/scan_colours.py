"""Choose a display colour for each scan ID."""

from zlib import crc32


# Alternate contrasting hues and lightness in catalogue order.
SCAN_PALETTE = (
    "#bcbd22", "#3182bd", "#d62728", "#1f77b4", "#ff7f0e", "#393b79", "#31a354", "#843c39",
    "#17becf", "#e377c2", "#637939", "#9467bd", "#e6550d", "#7b4173", "#2ca02c", "#8c564b",
)


def scan_colour(scan: str, scan_ids) -> str:
    """Pick the same display colour for a scan in the window and exported plots."""
    ids = list(scan_ids)
    index = ids.index(scan) if scan in ids else crc32(scan.encode())
    return SCAN_PALETTE[index % len(SCAN_PALETTE)]
