"""Format quality values for marker controls."""

from __future__ import annotations

from cloudet.core.circular_feature import SIGMA_FLOOR_MM


def sigma_text(sigma_mm: float | None) -> str:
    """Centre scatter in µm; below the lattice step it is shown as an upper bound."""
    if sigma_mm is None:
        return ""
    if float(sigma_mm) < SIGMA_FLOOR_MM:
        return f"<{SIGMA_FLOOR_MM*1e3:.0f}"
    return f"{float(sigma_mm)*1e3:.0f}"


def feature_quality_text(c: dict) -> str | None:
    """Tree quality column for a circular-feature circle, or None."""
    q = c.get("feature_quality")
    if not isinstance(q, dict):
        return None
    parts = []
    h = q.get("feature_height_mm")
    if h is not None:
        parts.append(f"h {float(h)*1e3:+.0f}um")
    s = q.get("center_sigma_mm")
    if s is not None:
        parts.append(f"σ {sigma_text(s)}um")
    # A value that could not be measured is None (stickers.with_rim_quality): shown as —.
    def num(key, fmt):
        v = q.get(key)
        return "—" if v is None else fmt.format(float(v))

    parts.append(f"mis {num('mismatch', '{:.0%}')}")
    parts.append(f"cov {num('feature_coverage', '{:.2f}')}/{num('ring_coverage', '{:.2f}')}")
    return "  ".join(parts)
