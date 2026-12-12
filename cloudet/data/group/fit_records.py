"""Select the fitted geometry and diagnostics written with a group."""

from cloudet.data.schema import (
    circle_from_json,
    circle_to_json,
    plane_from_json,
    plane_to_json,
)


_PLANE_FIELDS = (
    "plane_index",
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
    "source_plane_index",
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
    "support_plane_index",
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
    """Keep fit geometry and diagnostics that belong in the saved group."""
    if not summary:
        return summary
    output = {}
    planes = summary.get("planes")
    if isinstance(planes, list):
        output["planes"] = []
        for plane in planes:
            entry = _geometry_row(plane, _PLANE_FIELDS, plane_from_json, plane_to_json)
            if entry is not None:
                entry.pop("abcd", None)
                output["planes"].append(entry)

    circles = summary.get("circles")
    if isinstance(circles, list):
        output["circles"] = []
        for circle in circles:
            entry = _geometry_row(circle, _CIRCLE_FIELDS, circle_from_json, circle_to_json)
            if entry is not None:
                output["circles"].append(entry)

    if not output:
        return {key: value for key, value in summary.items() if key != "cylinders"} or None
    return output
