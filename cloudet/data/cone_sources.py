"""Identify the source names recorded on imported cone observations."""
import re


_NAME = re.compile(r"markers_位置\s*(\d+)(?:\s*\(\d+\))?\.txt", re.IGNORECASE)


def is_polyworks_cones(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def source_file(source):
    return source.rpartition(":")[0] if " (" in source else source
