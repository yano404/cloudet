"""Adapt overlap comparisons to surface sections."""

from cloudet.core.surface_sections import SECTION_BAND_MM, SECTION_SMOOTH_MM, sampled_surface_section


def face_gap_section(face, gaps, *, along, at_mm, band_mm=SECTION_BAND_MM, smooth_mm=SECTION_SMOOTH_MM):
    """Take a section of the registered scans in their common local frame."""
    return sampled_surface_section(face, {gap.scan: gap.uvh for gap in gaps}, along=along, at_mm=at_mm,
                          band_mm=band_mm, smooth_mm=smooth_mm)


def shown_points(gap):
    """What the zoomed view and the sections draw of a scan (u, v, h above P) and which points they are:
    a scan with its own pick of the face draws that pick's points, the points its plane was fitted to
    ("pick"); another its points within the calculation band around P passing the local plane test ("band")."""
    return gap.uvh, ("pick" if gap.summary.get("points") == "pick" else "band")
