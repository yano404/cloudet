"""Read text table cells and resolve their column names."""

from collections.abc import Callable, Mapping, Sequence
import csv
import io
import math


def text_table_rows(text: str, *, separators: Sequence[str] = (",",), whitespace: bool = False,
                    comments: bool = False, skip_empty: bool = True) -> list[list[str]]:
    """Read rows using the first matching separator allowed by the caller."""
    if comments:
        text = "\n".join(line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    first = next((line for line in text.splitlines() if line.strip()), "")
    if not first:
        return []
    separator = next((candidate for candidate in separators if candidate in first), None)
    if separator is None and whitespace:
        return [line.split() for line in text.splitlines() if line.strip()]
    rows = list(csv.reader(io.StringIO(text), delimiter=separator or separators[0]))
    return [row for row in rows if not skip_empty or any(cell.strip() for cell in row)]


def table_columns(header: Sequence[str], aliases: Mapping[str, Sequence[str]], *,
                  normalize: Callable[[str], str] = lambda label: label.strip().lower()) -> dict[str, int]:
    """Find each field's first recognized column."""
    names = [normalize(label) for label in header]
    columns = {}
    for field, candidates in aliases.items():
        for index, name in enumerate(names):
            if name in candidates and index not in columns.values():
                columns[field] = index
                break
    return columns


def named_cells(row: Sequence[str], columns: Mapping[str, int]) -> dict[str, str]:
    """Read named values, supplying an empty value for a missing cell."""
    return {key: row[index].strip() if index < len(row) else "" for key, index in columns.items()}


def enabled_cell(text: str, *, false_words, true_words) -> bool:
    """Read a use flag according to the caller's accepted words."""
    value = text.strip().lower()
    if not value:
        return True
    if value in false_words:
        return False
    if true_words is None or value in true_words:
        return True
    raise ValueError(f"cannot read {text!r} as yes/no")


def finite_number(text: str) -> float:
    """Read a numeric cell with no NaN or infinite value."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value
