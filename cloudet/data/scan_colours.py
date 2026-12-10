"""Choose a display colour for each scan ID."""

from zlib import crc32


# Stable display colours in scan-catalog order.
SCAN_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2",
                "#bcbd22", "#393b79", "#637939", "#843c39", "#7b4173", "#3182bd", "#e6550d", "#31a354")


def scan_colour(scan: str, scan_ids) -> str:
    """Pick the same display colour for a scan in the window and exported plots."""
    ids = list(scan_ids)
    index = ids.index(scan) if scan in ids else crc32(scan.encode())
    return SCAN_PALETTE[index % len(SCAN_PALETTE)]
