"""Marker text."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from cloudet.data.marker_types import (DEFAULT_CLASS, Observation)


_TRUE = {"1", "true", "yes", "y", "t", "on", "はい"}


_FALSE = {"0", "false", "no", "n", "f", "off", "いいえ", ""}


_ALIASES = {
    "scan": ("scan", "scan_id", "position", "station"),
    "marker": ("marker", "marker_id", "target", "cone", "name"),
    "x": ("x", "x_mm"),
    "y": ("y", "y_mm"),
    "z": ("z", "z_mm"),
    "use": ("use", "enabled"),
    "sigma_mm": ("sigma_mm", "sigma"),
    "note": ("note", "comment"),
    "class": ("class", "kind", "type"),
}


_DEFAULT_ORDER = ("scan", "marker", "x", "y", "z")


COLUMN_ORDER = (*_DEFAULT_ORDER, "use", "sigma_mm", "note", "class")


def _split_rows(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    first = lines[0]
    for cand in (",", "\t", ";"):
        if cand in first:
            return [
                [c.strip() for c in row]
                for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=cand)
            ]
    return [ln.split() for ln in lines]  # whitespace separated


def _parse_bool(s: str, where: str) -> bool:
    v = s.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"{where}: cannot read {s!r} as yes/no")


def parse_markers_text(text: str) -> list[Observation]:
    """Parse CSV / tab / semicolon / whitespace separated observations.

    Columns are ``scan, marker, x, y, z`` (optionally ``use``, ``sigma_mm``,
    ``note``, ``class``). A header row is one that names at least three known
    columns; with a header, columns are found by name (case-insensitive;
    common aliases such as ``target`` for ``marker`` work) and may be in any
    order. Without a header the columns are taken in :data:`COLUMN_ORDER`.
    No value is dropped silently: a value in a column the header does not
    name (or past the last column of :data:`COLUMN_ORDER`) is an error. Blank
    lines and ``#`` comments are skipped. Raises ``ValueError`` naming the
    bad row.
    """
    text = text.lstrip("﻿")
    rows = _split_rows(text)
    if not rows:
        raise ValueError("no data rows found")

    first = rows[0]
    known = {a for aliases in _ALIASES.values() for a in aliases}
    # A header row names its columns; a data row has numbers in x, y, z.
    has_header = sum(c.strip().lower() in known for c in first) >= 3
    if has_header:
        names = [c.strip().lower() for c in first]
        index: dict[str, int] = {}
        for key, aliases in _ALIASES.items():
            for i, name in enumerate(names):
                if name in aliases:
                    index[key] = i
                    break
        missing = [k for k in _DEFAULT_ORDER if k not in index]
        if missing:
            raise ValueError(
                f"header is missing column(s): {', '.join(missing)} "
                f"(found: {', '.join(first)})"
            )
        unknown = [c for i, c in enumerate(first) if c.strip() and i not in index.values()]
        if unknown:
            raise ValueError(
                f"header column(s) not understood: {', '.join(unknown)} "
                f"(known: {', '.join(COLUMN_ORDER)})"
            )
        body = rows[1:]
        first_line = 2
    else:
        index = {k: i for i, k in enumerate(COLUMN_ORDER)}
        body = rows
        first_line = 1

    out: list[Observation] = []
    for n, row in enumerate(body, start=first_line):
        where = f"row {n}"
        need = max(index[k] for k in _DEFAULT_ORDER) + 1
        if len(row) < need:
            raise ValueError(f"{where}: expected at least {need} columns, got {len(row)}")
        extra = [c for i, c in enumerate(row) if c.strip() and i not in index.values()]
        if extra:
            raise ValueError(
                f"{where}: value(s) {', '.join(map(repr, extra))} in no known column "
                + ("(columns are named by the header)" if has_header
                   else f"(without a header the columns are {', '.join(COLUMN_ORDER)})")
            )

        def cell(key: str) -> str | None:
            i = index.get(key)
            return row[i].strip() if i is not None and i < len(row) else None

        try:
            xyz = tuple(float(cell(k)) for k in ("x", "y", "z"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise ValueError(f"{where}: x, y, z must be numbers (got {row[index['x']:index['z'] + 1]})") from None
        use_s = cell("use")
        sigma_s = cell("sigma_mm")
        try:
            out.append(
                Observation(
                    scan=cell("scan") or "",
                    marker=cell("marker") or "",
                    xyz=xyz,  # type: ignore[arg-type]
                    use=True if not use_s else _parse_bool(use_s, where),
                    sigma_mm=float(sigma_s) if sigma_s else None,
                    note=cell("note") or "",
                    kind=(cell("class") or DEFAULT_CLASS).lower(),
                )
            )
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
    return out


def read_markers_csv(path: str | Path) -> list[Observation]:
    """Read observations from a CSV / TSV file (see :func:`parse_markers_text`)."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = Path(path).read_text(encoding="cp932")  # common for Japanese Excel
    try:
        return parse_markers_text(text)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


STICKER_CLASS = "sticker"
