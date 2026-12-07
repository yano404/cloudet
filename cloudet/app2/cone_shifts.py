"""Display text for the fitted PolyWorks cone shifts."""

__all__ = ["cone_shift_summary"]


def cone_shift_summary(doc):
    """Up to four rows for a card, with all positions and full values in its tooltip."""
    doc = doc or {}
    if not (doc.get("params") or {}).get("cone_position_shifts"):
        return [], ""
    estimates = sorted((doc.get("cone_shifts") or {}).values(), key=lambda b: -b["magnitude_mm"])
    rows, details = [], []
    for b in estimates:
        coords = b["b_mm"]
        direction = ", ".join(f"{abs(v)*1000:.0f} µm toward {'+' if v > 0 else '−'}{axis}"
                              for v, axis in zip(coords, "xyz") if abs(v) >= 0.0005) or "below 1 µm"
        sigma = b["direction_sigma_mm"]
        sigma_text = "—" if sigma is None else f"{sigma*1000:.0f} µm"
        line = (f"Cone shift · {b['position']} · |b| {b['magnitude_mm']*1000:.0f} µm · "
                f"in the scan's axes: {direction} · "
                f"1σ along b {sigma_text} · p {b['p']:.2g}")
        rows.append(line)
        details.append(f"{line}\nScans: {', '.join(b['scans'])}\n"
                       f"b in the scan's axes (µm): {', '.join(f'{v*1000:+.3f}' for v in coords)}\n"
                       "Covariance (µm²):\n" + "\n".join(
                           "  ".join(f"{v*1e6:.3f}" for v in row) for row in b["covariance_mm2"]))
    if not rows:
        return ["Cone shift · no device position qualifies"], ""
    if len(rows) > 4:
        rows = [*rows[:3], f"{len(rows) - 3} more device positions (hover for all values)"]
    return rows, "\n\n".join(details)
