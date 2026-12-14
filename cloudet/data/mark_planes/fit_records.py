"""Select the fitted geometry and diagnostics written with a Mark plane."""

import numpy as np

from cloudet.data.files import content_digest
from cloudet.data.schema import (
    circle_from_json,
    circle_to_json,
    plane_from_json,
    plane_to_json,
)


_PLANE_FIELDS = (
    "compute_backend",
    "normal",
    "d",
    "abcd",  # accepted on input; rewritten below
    "n_points",
    "status",
    "reasons",
    "bimodal",
    "mad_sigma_mm",
    "threshold_mm",
    "n_selected",
    "name",
    "inlier_indices_file",
    "inlier_n",
    "feature_side",  # no longer read (detection tries both sides); kept as saved
)


_CIRCLE_FIELDS = (
    "circle_index",
    "center",
    "normal",
    "diameter_mm",
    "diameter_fixed",
    "n_points",
    "status",
    "reasons",
    "mad_sigma_mm",
    "threshold_mm",
    "name",
    "name_auto",
    "n_selected",
    "inlier_indices_file",
    "inlier_n",
    "center_sigma_mm",
    "normal_offset_mm",
    "feature_normal",
    "feature_quality",
    "feature_params",
    "dot",
    "rim_check",
    "rim_refit",
    "rim_finish",
    "merge_source",
)


def _geometry_row(row, fields, read, write):
    if not isinstance(row, dict):
        return None
    entry = {key: row[key] for key in fields if key in row}
    try:
        geometry = read(entry)
    except (KeyError, TypeError, ValueError):
        return None
    entry.update(write(geometry))
    return entry


def fit_summary_record(summary: dict | None) -> dict | None:
    """Keep the fitted plane and circle fields used by a saved Mark record."""
    if not summary:
        return summary
    output = {}
    plane = _geometry_row(summary.get("plane"), _PLANE_FIELDS, plane_from_json, plane_to_json)
    if plane is not None:
        plane.pop("abcd", None)
    output["plane"] = plane

    circles = summary.get("circles")
    if isinstance(circles, list):
        output["circles"] = []
        for circle in circles:
            entry = _geometry_row(circle, _CIRCLE_FIELDS, circle_from_json, circle_to_json)
            if entry is not None:
                output["circles"].append(entry)

    return output


def fit_entries(summary, original):
    """Pair each normalized entity with the original carrying its selected rows."""
    if not summary:
        return
    if summary.get("plane") is not None:
        yield summary["plane"], original["plane"], "plane", None
    original_circles = {int(row.get("circle_index", index)): row
                        for index, row in enumerate(original.get("circles") or ())}
    for fallback, circle in enumerate(summary.get("circles") or ()):
        index = int(circle.get("circle_index", fallback))
        yield circle, original_circles[index], "cir", index


def source_inlier_rows(entry, plane_indices, *, label):
    """Resolve the indices of a fitted entity into the source cloud."""
    source = entry.get("inlier_source")
    local = entry.get("inlier_local")
    if source is not None:
        return np.asarray(source, dtype=np.int64)
    if local is None or plane_indices is None:
        return None
    local = np.asarray(local, dtype=np.int64)
    if local.size and (local.min() < 0 or local.max() >= len(plane_indices)):
        raise ValueError(f"{label}: inlier_local out of range for plane indices")
    return np.asarray(plane_indices, dtype=np.int64)[local]


def fit_content(fits, plane_indices):
    """Compare saved geometry and its actual point rows without generation filenames."""
    summary = fit_summary_record(fits)
    for entry, original, role, index in fit_entries(summary, fits):
        entry.pop("inlier_indices_file", None)
        entry.pop("inlier_n", None)
        rows = source_inlier_rows(original, plane_indices, label=f"{role} {index}")
        if rows is not None:
            entry.setdefault("n_points", len(rows))
            entry["inlier_rows_sha256"] = content_digest(rows.astype("<i8", copy=False).tobytes())
    return summary
