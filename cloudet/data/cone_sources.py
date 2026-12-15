"""Identify the source names recorded on imported cone observations."""
import re


_NAME = re.compile(r"markers_位置\s*(\d+)(?:\s*\(\d+\))?\.txt", re.IGNORECASE)


def polyworks_position_number(name: str) -> str | None:
    """Return the position number spelled in a PolyWorks cone filename."""
    match = _NAME.fullmatch(name)
    return match.group(1) if match is not None else None


def is_polyworks_cones(name: str) -> bool:
    """Whether the file name denotes a PolyWorks cone export."""
    return polyworks_position_number(name) is not None


def source_file(source):
    """Read the filename from a cone source that can include a reading label."""
    return source.rpartition(":")[0] if " (" in source else source
