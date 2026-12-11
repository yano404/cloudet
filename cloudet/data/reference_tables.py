"""Read and validate reference-point table rows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.data.references import RefObservation, RefPoint, References, World
from cloudet.data.table_input import enabled_cell, finite_number, named_cells, table_columns, text_table_rows


@dataclass(frozen=True)
class RowCheck:
    row: int  # row number or table index as supplied by the caller
    level: str  # "error" (the row is not taken) | "notice" | "info" (said, not counted as a notice)
    text: str


_HEAD = {"id": ("id", "name", "marker", "point", "label", "point_label"), "scan": ("scan", "scan_id"),
         "x": ("x",), "y": ("y",), "z": ("z",), "sigma": ("sigma", "sigma_mm", "s", "σ"),
         "use": ("use",), "class": ("class", "kind"), "note": ("note", "comment"),
         "sx": ("sx", "sigma_x"), "sy": ("sy", "sigma_y"), "sz": ("sz", "sigma_z")}


def _norm(h: str) -> str:
    h = h.strip().lower().replace(" ", "_").replace("-", "_")
    return h.split("[")[0].split("(")[0].strip("_")


def reference_columns(header: list[str]) -> dict[str, int]:
    """Map recognized reference point fields to column indices."""
    return table_columns(header, _HEAD, normalize=_norm)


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
        p = Path(text_or_path)
        text, source = p.read_text(encoding="utf-8-sig"), source or p.name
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
    refs, seen = References(), set()
    for i, row in enumerate(rows, start=start):
        cells = {key: str(row.get(key, "")).strip() for key in _HEAD}
        name = cells["id"]
        if not name:
            checks.append(RowCheck(i, "error", "no ID"))
            continue
        try:
            xyz = tuple(finite_number(cells[k]) for k in ("x", "y", "z"))
        except ValueError:
            checks.append(RowCheck(i, "error", f"{name}: a coordinate is not a number"))
            continue
        cov = None
        try:
            if default_sigma_mm is not None and "/" in cells["sigma"]:  # per axis, as the table writes one ("a / b / c")
                parts = [t.strip() for t in cells["sigma"].split("/")]
                if len(parts) != 3:
                    raise ValueError(cells["sigma"])
                sig = [finite_number(t) for t in parts]
            elif cells["sigma"]:
                sig = [finite_number(cells["sigma"])] * 3
            elif any(cells[k] for k in ("sx", "sy", "sz")):
                if not all(cells[k] for k in ("sx", "sy", "sz")):
                    checks.append(RowCheck(i, "error", f"{name}: σ given for some axes only"))
                    continue
                sig = [finite_number(cells[k]) for k in ("sx", "sy", "sz")]
            else:
                sig = None
            if sig is not None:
                if min(sig) < 0:
                    raise ValueError("negative")
                cov = np.diag(np.square(sig))
        except ValueError:
            checks.append(RowCheck(i, "error", f"{name}: σ is not a number of 0 or more"))
            continue
        scan = cells["scan"] if per_scan else None
        if per_scan and default_sigma_mm is not None and cov is not None and len(set(np.diag(cov))) > 1:
            checks.append(RowCheck(i, "error", f"{name}: σ differs per axis ({' / '.join(f'{v:g}' for v in np.sqrt(np.diag(cov)))}); "
                                               "markers.json holds one σ per observation: give one σ"))
            continue
        if per_scan and not scan:
            checks.append(RowCheck(i, "error", f"{name}: no scan"))
            continue
        try:
            use = enabled_cell(cells["use"], true_words=("true", "1", "yes"), false_words=("false", "0", "no"))
        except ValueError:
            checks.append(RowCheck(i, "error", f"{name}: use is {cells['use']!r} (true or false)"))
            continue
        key = (scan, name)
        if key in seen:
            checks.append(RowCheck(i, "error", f"{name}" + (f" in {scan}" if scan else "") + " twice; the first is kept"))
            continue
        if per_scan and scans and scan not in scans:
            checks.append(RowCheck(i, "error", f"{name}: unknown scan {scan!r}"))
            continue
        seen.add(key)
        if cov is None and per_scan and default_sigma_mm is not None:
            checks.append(RowCheck(i, "info", f"{name}: σ: file default {default_sigma_mm:g} mm"))
        elif cov is None:
            checks.append(RowCheck(i, "notice", f"{name}: no σ (its covariance is not in the file)"))
        if known_ids is not None and name not in known_ids:
            checks.append(RowCheck(i, "notice", f"{name}: tied to no marker or Mark point"))
        kind = cells["class"].lower() or "cone"
        if marker_storage:
            reason = _marker_storage_error(kind, cells["sigma"])
            if reason:
                checks.append(RowCheck(i, "error", f"{name}: {reason}"))
                continue
        try:
            p = refs.point(name)
        except KeyError:
            p = RefPoint(name)
            refs.points.append(p)
        if per_scan:
            p.observations.append(RefObservation(scan, xyz, cov, use, cells["note"], row.get("source") or f"{source}:{i}",
                                                 kind))
        else:
            p.world = World(xyz, cov, "none")
    return refs, checks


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
