"""Select the fitted geometry and diagnostics written with a Mark plane."""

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
