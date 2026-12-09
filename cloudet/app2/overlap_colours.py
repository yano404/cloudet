"""Colours for the points and labels of an overlap."""

import colorsys

FACE_COLOURS = ("#e11d48", "#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d",
                "#9333ea", "#0d9488", "#ea580c", "#4f46e5")  # face A, B, C, … (the faces shown only)
UNFACED = "#9ca3af"  # the ICP's points on no face shown


def face_colour(index: int) -> str:
    """Face k's colour: distinct for every face shown (12 set ones, then hues spread out)."""
    if index < len(FACE_COLOURS):
        return FACE_COLOURS[index]
    h = (index * 0.618034) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.8)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
