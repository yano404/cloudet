"""Read and validate reference-point table rows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.data.references import RefObservation, RefPoint, References, World
from cloudet.data.table_input import enabled_cell, finite_number, named_cells, table_columns, text_table_rows


@dataclass(frozen=True)
class RowCheck:
    """An error, notice or explanation about a single input row."""

    row: int  # row number or table index as supplied by the caller
    level: str  # "error" (the row is not taken) | "notice" | "info" (said, not counted as a notice)
    text: str


_HEAD = {"id": ("id", "name", "marker", "point", "label", "point_label"), "scan": ("scan", "scan_id"),
         "x": ("x",), "y": ("y",), "z": ("z",), "sigma": ("sigma", "sigma_mm", "s", "σ"),
         "use": ("use",), "class": ("class", "kind"), "note": ("note", "comment"),
         "sx": ("sx", "sigma_x"), "sy": ("sy", "sigma_y"), "sz": ("sz", "sigma_z")}


def _normalize_header(heading: str) -> str:
    heading = heading.strip().lower().replace(" ", "_").replace("-", "_")
    return heading.split("[")[0].split("(")[0].strip("_")


def reference_columns(header: list[str]) -> dict[str, int]:
    """Map recognized reference point fields to column indices."""
    return table_columns(header, _HEAD, normalize=_normalize_header)


def import_table(text_or_path, *, scans=(), known_ids=None, source: str = "",
                 default_sigma_mm: float | None = None) -> tuple[References, list[RowCheck]]:
    """A table as reference points, and the checks of its rows (rows with an error are not taken). With a scan
    column: observations per scan; without: world positions (used as ``none`` until a person chooses). σ (or
    sx, sy, sz) gives a diagonal covariance; without it the covariance is not in the file (None).
    ``scans``: the project's scans (an unknown one is an error); ``known_ids``: names something else carries
    (markers, Mark's points) — an ID among none of them is said.

    ``default_sigma_mm`` (the σ an observation without its own takes: markers.json's ``sigma_mm``): given, an
    observation per scan without σ is told as ``info`` ("σ: file default …", not a notice: it is how the file is
    meant to be read), and one with σ different per axis (sx, sy, sz, or "a / b / c") is an error on that row
    (markers.json holds one σ per observation). Not given: both as before (a notice "no σ"; per axis kept)."""
    if isinstance(text_or_path, Path) or (isinstance(text_or_path, str) and "\n" not in text_or_path
                                        and Path(text_or_path).is_file()):
        path = Path(text_or_path)
        text, source = path.read_text(encoding="utf-8-sig"), source or path.name
    else:
        text = str(text_or_path)
    rows = text_table_rows(text)
    if not rows:
        return References(), [RowCheck(1, "error", "the table is empty")]
    columns = reference_columns(rows[0])
    for key, caption in (("id", "name"), ("x", "x"), ("y", "y"), ("z", "z")):
        if key not in columns:
            return References(), [RowCheck(1, "error", f"no {caption} column (header: {', '.join(rows[0])})")]
    return check_reference_rows([named_cells(row, columns) for row in rows[1:]], per_scan="scan" in columns,
                                source=source, start=2, scans=scans, known_ids=known_ids,
                                default_sigma_mm=default_sigma_mm)


def check_reference_rows(rows, *, per_scan, scans=(), known_ids=None, source="", start=0,
                         default_sigma_mm=None, marker_storage=False):
    """Check named cells, returning references and row-specific diagnostics."""
    checks = []
    scans = set(scans)
    references, seen_rows = References(), set()
    for row_number, row in enumerate(rows, start=start):
        cells = {key: str(row.get(key, "")).strip() for key in _HEAD}
        name = cells["id"]
        if not name:
            checks.append(RowCheck(row_number, "error", "no ID"))
            continue
        try:
            xyz = tuple(finite_number(cells[k]) for k in ("x", "y", "z"))
        except ValueError:
            checks.append(RowCheck(row_number, "error", f"{name}: a coordinate is not a number"))
            continue
        try:
            covariance = _cell_covariance(cells, allow_slash=default_sigma_mm is not None)
        except ValueError as error:
            checks.append(RowCheck(row_number, "error", f"{name}: {error}"))
            continue
        scan = cells["scan"] if per_scan else None
        if per_scan and default_sigma_mm is not None and covariance is not None and len(set(np.diag(covariance))) > 1:
            deviations = " / ".join(f"{sigma:g}" for sigma in np.sqrt(np.diag(covariance)))
            checks.append(RowCheck(row_number, "error", f"{name}: σ differs per axis ({deviations}); "
                                                        "markers.json holds one σ per observation: give one σ"))
            continue
        if per_scan and not scan:
            checks.append(RowCheck(row_number, "error", f"{name}: no scan"))
            continue
        try:
            use = enabled_cell(cells["use"], true_words=("true", "1", "yes"), false_words=("false", "0", "no"))
        except ValueError:
            checks.append(RowCheck(row_number, "error", f"{name}: use is {cells['use']!r} (true or false)"))
            continue
        reading_id = row.get("reading_id", "")
        row_key = reading_id if per_scan else name
        if row_key and row_key in seen_rows:
            item = f"{name} in {scan}" if scan else name
            checks.append(RowCheck(row_number, "error", f"{item} twice; the first is kept"))
            continue
        if per_scan and scans and scan not in scans:
            checks.append(RowCheck(row_number, "error", f"{name}: unknown scan {scan!r}"))
            continue
        if row_key:
            seen_rows.add(row_key)
        checks.extend(_reference_notices(row_number, name, covariance, per_scan, default_sigma_mm, known_ids))
        kind = cells["class"].lower() or "cone"
        if marker_storage:
            reason = _marker_storage_error(kind, cells["sigma"])
            if reason:
                checks.append(RowCheck(row_number, "error", f"{name}: {reason}"))
                continue
        if per_scan:
            observation = RefObservation(scan, xyz, covariance, use, cells["note"],
                                         row.get("source") or f"{source}:{row_number}", kind, reading_id=reading_id)
            _add_reference_point(references, name).observations.append(observation)
        else:
            _add_reference_point(references, name).world = World(xyz, covariance, "none")
    return references, checks


def _add_reference_point(references, name):
    """Find or insert the point before attaching its reference coordinates."""
    try:
        return references.point(name)
    except KeyError:
        point = RefPoint(name)
        references.points.append(point)
        return point


def _reference_notices(index, name, covariance, per_scan, default_sigma_mm, known_ids):
    if covariance is None and per_scan and default_sigma_mm is not None:
        yield RowCheck(index, "info", f"{name}: σ: file default {default_sigma_mm:g} mm")
    elif covariance is None:
        yield RowCheck(index, "notice", f"{name}: no σ (its covariance is not in the file)")
    if known_ids is not None and name not in known_ids:
        yield RowCheck(index, "notice", f"{name}: tied to no marker or Mark point")


def _cell_covariance(cells, *, allow_slash):
    sigma = cells["sigma"]
    axes = [cells[key] for key in ("sx", "sy", "sz")]
    if allow_slash and "/" in sigma:
        parts = [part.strip() for part in sigma.split("/")]
    elif sigma:
        parts = [sigma] * 3
    elif any(axes):
        if not all(axes):
            raise ValueError("σ given for some axes only")
        parts = axes
    else:
        return None
    try:
        if len(parts) != 3:
            raise ValueError("expected three axes")
        values = [finite_number(part) for part in parts]
        if min(values) < 0:
            raise ValueError("negative")
    except ValueError:
        raise ValueError("σ is not a number of 0 or more") from None
    return np.diag(np.square(values))


def _marker_storage_error(kind, sigma):
    if kind == "sticker":
        return "class 'sticker' comes from the fitted circles"
    try:
        zero = float(sigma) == 0.0
    except ValueError:
        zero = False
    if zero:
        return "σ 0 cannot be written to markers.json (the adjustment needs σ > 0); leave it empty for 'not given'"
    return ""
