"""Display names and fitted point counts for Mark entities."""


def circle_label(circle: dict) -> str:
    """Return the marker's assigned name or its default circle label."""
    name = circle.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return f"cir{int(circle.get('circle_index', 0))}"


def fit_point_count(geometry, count):
    """Distinguish points retained by the fit from all points in its selected region."""
    selected = geometry.get("n_selected")
    if selected is not None and selected != count:
        return f"{count:,} of {selected:,} pts used"
    return f"{count:,} pts"
