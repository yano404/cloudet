"""Display names for a plane's measured circles."""


def circle_label(circle: dict) -> str:
    """Return the marker's assigned name or its default circle label."""
    name = circle.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return f"cir{int(circle.get('circle_index', 0))}"
