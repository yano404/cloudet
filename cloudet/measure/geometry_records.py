"""Serialize and export the result of geometry reduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from cloudet.core.plane import Plane
from cloudet.data.schema import MULTISCAN_RECIPE_VERSION, RECIPE_VERSION, migrate_recipe
from cloudet.data.group_refs import bind_recipe_groups
from cloudet.data.files import json_digest
from cloudet.data.exports import read_export_or_record, write_export
from cloudet.data.formats import GEOMETRY, GEOMETRY_SUMMARY, RECIPE, store_payload
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.measure.reduction_session import ReductionSession


@dataclass
class ReductionResult:
    planes: dict[str, dict] = field(default_factory=dict)
    lines: dict[str, dict] = field(default_factory=dict)
    points: dict[str, dict] = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)
    source_project: str = ""
    exported: list[str] = field(default_factory=list)
    # Optional view pose used when writing aligned coordinates. Survey
    # recipe echo is never transformed.
    frame: dict | None = None
    # Optional copy of planes/lines/points in the aligned frame.
    aligned: dict | None = None
    # Evaluated measurements (distances / angles). Invariant under Align Z.
    measures: list[dict] | None = None
    # Across scans (cloudet.measure.multiscan): the registration used, surface error, notes. The 1σ of each
    # entity / measure is in its record (``sigma``). Absent for a single-scan reduction.
    uncertainty: dict | None = None
    inputs: tuple = field(default=(), compare=False)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "version": RECIPE_VERSION,
            "units": "mm",
            "source_project": self.source_project,
            "recipe": self.recipe,
            "planes": self.planes,
            "lines": self.lines,
            "points": self.points,
        }
        if self.exported:
            out["export"] = list(self.exported)
        if self.frame:
            out["frame"] = self.frame
        if self.aligned:
            out["aligned"] = self.aligned
        if self.measures:
            out["measures"] = list(self.measures)
        if self.uncertainty:
            out["uncertainty"] = self.uncertainty
        return out


def load_recipe(path: str | Path) -> dict:
    doc = read_export_or_record(path, "face_recipe", RECIPE)
    if int(doc.get("version", 1)) > MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"unsupported recipe version {doc.get('version')}")
    if doc.get("units", "mm") != "mm":
        raise ValueError(f"recipe units must be mm, got {doc.get('units')!r}")
    return bind_recipe_groups(path, migrate_recipe(doc))


def _recipe_fingerprint(recipe: dict) -> dict:
    return {"sha256": json_digest(recipe, separators=(",", ":")), "echo": recipe}


def export_reduction_result(
    session: ReductionSession,
    *,
    source_project: str = "",
    export: list[str] | None = None,
    aligned_frame=None,
) -> ReductionResult:
    """Build ``ReductionResult`` for CLI/GUI export with optional Align Z copy."""
    result = session.to_result(source_project=source_project, export=export)
    if aligned_frame is not None:
        from cloudet.measure.frame import with_aligned_copy

        result = with_aligned_copy(result, aligned_frame)
    return result


def write_geometry_json(path: str | Path, result: ReductionResult, *, project_record: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if project_record:
        return store_payload(path, GEOMETRY, result.to_dict(), inputs=result.inputs)
    return write_export(path, "geometry", result.to_dict(), inputs=result.inputs)


def geometry_summary_path(geometry_path: str | Path) -> Path:
    """Sibling path for the slim summary next to a full geometry.json."""
    path = Path(geometry_path)
    if path.name == "geometry.json":
        return path.with_name("geometry_summary.json")
    return path.with_name(f"{path.stem}_summary.json")


def geometry_summary_dict(result: ReductionResult) -> dict:
    """Slim view: entity names + coordinates (aligned frame when available).

    Includes only ``result.exported`` ids when that list is non-empty; otherwise
    all entities. Drops recipe echo, provenance, parents, and quality metadata.
    """
    use_aligned = isinstance(result.aligned, dict)
    if use_aligned:
        planes_src = result.aligned.get("planes") or {}
        lines_src = result.aligned.get("lines") or {}
        points_src = result.aligned.get("points") or {}
        frame_label = "aligned"
    else:
        planes_src = result.planes
        lines_src = result.lines
        points_src = result.points
        frame_label = "survey"

    wanted = [str(x) for x in (result.exported or [])]
    if wanted:

        def _select(mapping: dict) -> dict:
            return {k: mapping[k] for k in wanted if k in mapping}
    else:

        def _select(mapping: dict) -> dict:
            return dict(mapping)

    planes_out: dict[str, dict] = {}
    for eid, rec in _select(planes_src).items():
        if not isinstance(rec, dict):
            continue
        if "normal" in rec and "d" in rec:
            planes_out[eid] = {
                "normal": list(rec["normal"]),
                "d": float(rec["d"]),
            }
        elif "abcd" in rec:
            plane = Plane.from_array(rec["abcd"])
            planes_out[eid] = {
                "normal": plane.normal.tolist(),
                "d": float(plane.d),
            }

    lines_out: dict[str, dict] = {}
    for eid, rec in _select(lines_src).items():
        if not isinstance(rec, dict):
            continue
        if "point" in rec and "direction" in rec:
            lines_out[eid] = {
                "point": list(rec["point"]),
                "direction": list(rec["direction"]),
            }

    points_out: dict[str, dict] = {}
    for eid, rec in _select(points_src).items():
        if not isinstance(rec, dict):
            continue
        if "xyz" in rec:
            points_out[eid] = {"xyz": list(rec["xyz"])}

    # across scans: each entity's total 1σ (mm) beside its coordinates, in the summary's frame
    for out_map, src in ((planes_out, planes_src), (lines_out, lines_src), (points_out, points_src)):
        for eid, rec in out_map.items():
            sig = (src.get(eid) or {}).get("sigma") if isinstance(src.get(eid), dict) else None
            if isinstance(sig, dict) and sig.get("total_mm") is not None:
                rec["sigma_mm"] = float(sig["total_mm"])
    out: dict[str, Any] = {
        "units": "mm",
        "frame": frame_label,
        "planes": planes_out,
        "lines": lines_out,
        "points": points_out,
    }
    return out


def write_geometry_summary_json(
    path: str | Path, result: ReductionResult, *, project_record: bool = True
) -> Path:
    """Write ``geometry_summary.json`` (or a custom path) for human-facing use."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if project_record:
        return store_payload(path, GEOMETRY_SUMMARY, geometry_summary_dict(result), inputs=result.inputs)
    return write_export(path, "geometry_summary", geometry_summary_dict(result), inputs=result.inputs)


def write_recipe_json(path: str | Path, recipe: dict) -> Path:
    path = Path(path)
    return store_payload(path, RECIPE, bind_recipe_groups(path, recipe))
