"""Read photogrammetry tables and check their named cells."""

import math
import re
from pathlib import Path

import numpy as np

from cloudet.data.constants import TWO_NAMES_MM
from cloudet.data.files import read_bytes
from cloudet.data.photogrammetry import PhotoPoint, photogrammetry_unit_mm
from cloudet.data.table_input import enabled_cell, finite_number, named_cells, table_columns, text_table_rows


_NO_TEXT_POINTS = "The table contains no photogrammetry points."


_COLUMNS = {
    "name": ("name", "point", "point_name", "point_label", "point_id", "label", "id", "target", "target_name",
             "target_id", "marker", "marker_name"),
    "x": ("x", "x_mm"),
    "y": ("y", "y_mm"),
    "z": ("z", "z_mm"),
    "sigma_mm": ("sigma_mm", "sigma", "s", "std", "sd"),
    "sx": ("sx", "sigma_x", "σx", "σ_x", "std_x", "sd_x", "stdev_x", "stddev_x", "x_sigma", "x_std", "sx_mm"),
    "sy": ("sy", "sigma_y", "σy", "σ_y", "std_y", "sd_y", "stdev_y", "stddev_y", "y_sigma", "y_std", "sy_mm"),
    "sz": ("sz", "sigma_z", "σz", "σ_z", "std_z", "sd_z", "stdev_z", "stddev_z", "z_sigma", "z_std", "sz_mm"),
    "use": ("use", "enabled"),
    "note": ("note", "comment"),
}


_NO = {"0", "no", "n", "false", "f", "off"}
_YES = {"1", "yes", "y", "true", "t", "on"}


def photo_use(text: str, *, editing: bool = False) -> bool:
    """Interpret a photo table's use flag with the input's accepted words."""
    return enabled_cell(str(text), false_words=_NO, true_words=_YES if editing else None)


def _norm_header(h: str) -> str:
    """``" Sigma X (mm)"`` → ``"sigma_x"``: lower case, brackets and their contents
    dropped, spaces, dots and hyphens as one ``_``."""
    h = re.sub(r"[\(\[\{][^)\]\}]*[\)\]\}]", " ", h.strip().lower())
    return re.sub(r"[\s_.\-]+", "_", h.strip()).strip("_")


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def parse_photogrammetry_text(text: str, *, units: str = "mm") -> list[PhotoPoint]:
    """Points from CSV / TSV / pasted text: ``name, x, y, z`` and optionally
    ``sigma_mm`` (or ``sx, sy, sz``), ``use``, ``note``, by header (matched
    after :func:`_norm_header`, with the aliases in ``_COLUMNS``). Without a
    header the columns are ``name, x, y, z``. Coordinates are in ``units``
    (read in mm); sigmas in mm."""
    unit = photogrammetry_unit_mm(units)
    rows = text_table_rows(text.lstrip("\ufeff").strip(), separators=("\t", ","))
    if not rows:
        raise ValueError(_NO_TEXT_POINTS)
    if len(rows[0]) >= 4 and _is_number(rows[0][1]):
        cols = {"name": 0, "x": 1, "y": 2, "z": 3}
        body = rows
    else:
        cols = table_columns(rows[0], _COLUMNS, normalize=_norm_header)
        missing = [k for k in ("name", "x", "y", "z") if k not in cols]
        if missing:
            found = ", ".join(repr(c) for c in rows[0])
            accepted = "; ".join(f"{k}: {', '.join(_COLUMNS[k])}" for k in missing)
            raise ValueError(f"missing column(s): {', '.join(missing)}. Headers found: {found}. "
                             f"Accepted (case, spaces and units in brackets ignored): {accepted}")
        body = rows[1:]
    if not body:
        raise ValueError(_NO_TEXT_POINTS)

    out = []
    for number, row in enumerate(body, start=1):
        try:
            out.append(photo_point_from_cells(named_cells(row, cols), unit=unit))
        except ValueError as error:
            raise ValueError(f"row {number}: {error}") from None
    return out


def photo_point_from_cells(row: dict, *, unit: float = 1.0, editing: bool = False, retained_covariance=None) -> PhotoPoint:
    """Read one row of photo coordinates and uncertainty from named cells."""
    name = row.get("name", "").strip()
    if editing and not name:
        raise ValueError("no name")
    number = finite_number if editing else float
    try:
        xyz = tuple(number(row.get(key, "")) * unit for key in ("x", "y", "z"))
    except ValueError:
        if not editing:
            raise
        raise ValueError(f"{name}: a coordinate is not a number") from None
    sigma, covariance = _photo_cell_uncertainty(row, name, editing, retained_covariance)
    text = row.get("use", "")
    try:
        use = photo_use(text, editing=editing)
    except ValueError:
        raise ValueError(f"{name}: use is {text!r} (true or false)") from None
    return PhotoPoint(name, xyz, use=use, sigma_mm=sigma, covariance=covariance, note=row.get("note", ""))


def _photo_cell_uncertainty(row, name, editing, retained_covariance):
    axes = [row.get(key, "").strip() for key in ("sx", "sy", "sz")]
    sigma = row.get("sigma_mm", "")
    if editing and any(axes) and not all(axes):
        raise ValueError(f"{name}: σ given for some axes only")
    if not all(axes):
        return (float(sigma) if sigma else None), None
    try:
        values = [float(axis) for axis in axes]
    except ValueError:
        if not editing:
            raise
        raise ValueError(f"{name}: σ is not a number") from None
    if editing:
        if min(values) <= 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"{name}: σ must be more than 0")
        if retained_covariance is not None:
            return None, retained_covariance
        if len(set(values)) == 1:
            return values[0], None
    return (float(sigma) if sigma else None), tuple(
        tuple(value ** 2 if row_index == axis else 0.0 for axis, value in enumerate(values))
        for row_index in range(3)
    )


def read_photogrammetry_csv(path: str | Path, *, units: str = "mm") -> list[PhotoPoint]:
    """:func:`parse_photogrammetry_text` of a CSV / TSV file (UTF-8, with or without BOM).
    The GUI's Import CSV… and ``cloudet photogrammetry import`` both read through this."""
    return parse_photogrammetry_text(read_bytes(path).decode("utf-8-sig"), units=units)


def photogrammetry_warnings(points: list[PhotoPoint], *, same_point_mm: float = TWO_NAMES_MM) -> list[str]:
    """Warnings about read points (the read goes on): pairs closer than
    ``same_point_mm``, most likely one point under two names."""
    if len(points) < 2:
        return []
    from scipy.spatial import cKDTree

    xyz = np.array([p.xyz for p in points], dtype=np.float64)
    out = []
    for i, j in sorted(cKDTree(xyz).query_pairs(same_point_mm)):
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        out.append(f"{points[i].name} and {points[j].name} are {d:.2f} mm apart: one point under two names? "
                   "(exclude one before matching)")
    return out


def describe_photogrammetry(points: list[PhotoPoint], *, units: str | None = None,
                            default_sigma_mm: float | None = None) -> list[str]:
    """What was read, for the GUI and the CLI alike: the number of points, how
    many have a sigma of their own (the others take the default), and the
    warnings of :func:`photogrammetry_warnings`, one per line (``"warning: …"``)."""
    n = len(points)
    own = sum(1 for p in points if p.sigma_mm is not None or p.covariance is not None)
    head = f"{n} points" + (f" ({units})" if units else "")
    if own == n:
        head += ", all with their own sigma"
    else:
        dflt = f"the default sigma ({default_sigma_mm:g} mm)" if default_sigma_mm is not None else "the default sigma"
        head += f", {own} with their own sigma; {n - own} take {dflt}"
    return [head] + [f"warning: {w}" for w in photogrammetry_warnings(points)]
