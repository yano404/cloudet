"""Helpers the tests share and cloudet does not use: a group writer for fixtures, short readers and an
in-memory repository.


"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from cloudet.core.picking import PickParams
from cloudet.core.plyio import write_ply_xyz
from cloudet.data import formats
from cloudet.data.files import write_json_atomic
from cloudet.data.formats import encode_payload, payload_versions
from cloudet.data.operations.operation_history import OPERATION_HISTORY, operation_history_path, publish_operation_history
from cloudet.data.records import RecordFormat, read_record, record_document, write_record
from cloudet.data.mark_planes.files import commit_planes, scan_plane_docs, scan_plane_files, warn_unreadable
from cloudet.mark.plane_model import PlaneRegion, PlaneSummary, LoadedScan
from cloudet.data.mark_planes.storage import plane_files_for_id, stage_plane
from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
from cloudet.register.adjust import Adjustment, PairEdge
from cloudet.data.layout import scan_dir
from cloudet.register.adjustment_observations import EdgeObservation
from cloudet.mark.stickers import StickerCircle, circles_from_docs


def load_plane_doc(project_dir: Path, plane_id: int) -> dict | None:
    """Read a fixture's group document through the project reader."""
    files = plane_files_for_id(project_dir, plane_id)
    return None if files is None else files.doc


def load_plane_docs(project_dir: str | Path) -> list[dict]:
    """Read the fixture's group documents after opening any pending update."""
    directory = Path(project_dir)
    docs, unreadable = scan_plane_docs(directory)
    warn_unreadable(directory, unreadable)
    return docs


def read_project_json(path: Path) -> dict:
    """Read the domain payload for assertions about a project record or export."""
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict) or "format" not in document:
        return document
    name = document["format"]
    if name.startswith("cloudet.export."):
        return read_record(path, RecordFormat(name, 1))["body"]
    if name.startswith("cloudet.cache."):
        return formats.load_cache(path, name.removeprefix("cloudet.cache."), document["version"])
    kind = next(value for value in vars(formats).values()
                if isinstance(value, RecordFormat) and value.name == name)
    return formats.load_payload(path, kind)


def project_record_document(kind, values):
    """Build a record for reader tests, allowing invalid domain values or version."""
    version = values.get("version", kind.version)
    units = values.get("units", "mm")
    payload = {key: value for key, value in values.items() if key not in ("units", "legacy_units")}
    if version not in payload_versions(kind):
        payload.pop("version", None)
    document = record_document(kind, encode_payload(kind, payload))
    if "legacy_units" in values:
        document["body"]["legacy_units"] = values["legacy_units"]
    document["units"] = units
    if version not in payload_versions(kind):
        document["version"] = version
    return document


def write_project_record(path, kind, values):
    """Write a reader test fixture without pre-validating its domain values."""
    return write_json_atomic(path, project_record_document(kind, values))


def save_operation_history(root, history, *, expected_version):
    """Write a fixture through the checked operation publication."""
    with publish_operation_history(root, history, expected_version=expected_version) as path:
        return path


def write_earlier_operations(root, history):
    """Install a sequence written by an earlier version to test refusal."""
    return write_record(operation_history_path(root), OPERATION_HISTORY, history.record_values(), root=root)


def write_earlier_mark_group(scan, number, heights, *, marker=False, old_coefficients=False):
    """Write a pre-conversion group and the vertex files it references."""
    groups = scan / "groups"
    groups.mkdir(parents=True, exist_ok=True)
    stem = f"group_{number:03d}"
    record = groups / f"{stem}.json"
    points = np.array([[0, 0, height] for height in heights] + [[1, 0, 0], [0, 1, 0]], dtype=float)
    write_ply_xyz(groups / f"{stem}.ply", points)
    np.save(groups / f"{stem}_indices.npy", np.arange(len(points)))
    fits = []
    for index, height in enumerate(heights):
        attachment = f"{stem}_p{index}_indices.npy"
        np.save(groups / attachment, np.array([index]))
        coefficients = {"abcd": [0, 0, 1, -height]} if old_coefficients else {"normal": [0, 0, 1], "d": -height}
        fits.append({"plane_index": index, **coefficients, "inlier_indices_file": attachment})
    circles = ([{"circle_index": 4, "support_plane_index": 1, "center": [0, 0, heights[1]],
                 "normal": [0, 0, 1], "diameter_mm": 20.32,
                 "dot": {"face_xyz": [0, 0, heights[1]], "height_mm": 0.15, "normal": [0, 0, 1]}}]
               if marker else [])
    record.write_text(json.dumps({"version": 2, "group_id": number, "name": f"G{number}",
                                  "num_points": len(points), "fit": {"planes": fits, "circles": circles}}))
    return record


# --------------------------------------------------------------------------- a group on disk


def save_plane(
    project_dir: str | Path,
    plane_id: int,
    name: str,
    points: np.ndarray,
    indices: np.ndarray | None,
    coarse_plane: np.ndarray | None,
    clicked: np.ndarray | None,
    color: np.ndarray | None = None,
    detection: PickParams | None = None,
    fit_summary: dict | None = None,
) -> Path:
    """Write one group in ``project_dir/planes`` through cloudet's own writer (``stage_plane`` and
    ``commit_planes``, as the model's repository does). Returns its json path."""

    def stage(stager) -> None:
        stage_plane(stager.plane(plane_id), plane_id, name, points, indices, coarse_plane, clicked,
                    color=color, detection=detection, fit_summary=fit_summary)

    commit_planes(Path(project_dir), stage, replaced={int(plane_id)})
    return Path(project_dir) / "planes" / f"plane_{int(plane_id):03d}.json"


def load_inlier_indices(project_dir: str | Path, plane_id: int, kind: str, index: int) -> np.ndarray | None:
    """The source-cloud indices one fit of a saved group used (``kind``: planes, circles)."""
    groups, _bad = scan_plane_files(Path(project_dir))
    files = next((g for g in groups if g.plane_id == int(plane_id)), None)
    path = None if files is None else files.inliers.get(("plane", None) if kind in ("plane", "planes") else ("cir", int(index)))
    return None if path is None else np.load(path)


def load_scan_docs(root: str | Path, scan_id: str) -> list[dict]:
    """The saved group documents for one scan."""
    directory = scan_dir(root, scan_id)
    return load_plane_docs(directory) if (directory / "planes").is_dir() else []


def sticker_observations(project: str | Path, scan: str, *, select=None) -> list[StickerCircle]:
    """The circles saved in ``project``'s groups, as sticker circles of ``scan``."""
    return circles_from_docs(load_plane_docs(project), scan, select=select)


def edge_prediction_test(b: Adjustment, edge: PairEdge, weight_scale: float = 1.0):
    """The edge's exact leave-one-out test against ``b``, an adjustment made without it."""
    if b.solution is None:
        raise ValueError("this adjustment keeps no solution to predict from")
    return EdgeObservation(edge).prediction_test(b.solution, weight_scale)


# --------------------------------------------------------------------------- the model without disk


@dataclass
class InMemoryRepository:
    """A ``ProjectModel`` repository that keeps the groups in memory and counts loads and saves."""

    data: dict[str, tuple[PlaneRegion, ...]] = field(default_factory=dict)
    n_loads: int = 0
    n_saves: int = 0

    def load(self, sid: str) -> LoadedScan:
        self.n_loads += 1
        return LoadedScan(tuple(self.data.get(sid, ())))

    def peek(self, sid: str) -> list[PlaneSummary]:
        return [PlaneSummary.of(g) for g in self.data.get(sid, ())]

    def save(self, sid: str, groups: Sequence[PlaneRegion], *, delete: Iterable[int] = ()) -> None:
        self.n_saves += 1
        gone = {int(i) for i in delete} | {g.id for g in groups}
        kept = [g for g in self.data.get(sid, ()) if g.id not in gone]
        self.data[sid] = tuple(sorted([*kept, *groups], key=lambda g: g.id))


def sample_name_rules():
    """Return naming rules for the synthetic photogrammetry points."""
    faces = tuple(FaceRule(name, letter) for letter, name in (
        ("L", "left"), ("R", "right"), ("T", "top"), ("U", "upstream"), ("D", "downstream"), ("B", "bottom"),
    ))
    examples = (
        ("COVER", ("COVER",)), ("BASE", ("BASE",)), ("Block One", ("BL1",)), ("Duct between blocks", ("DT", "TD")),
        ("Block Two", ("BL2",)), ("Rail", ("RAIL",)), ("BOX", ("BOX",)), ("Panel One", ("PN1",)), ("Panel Two", ("PN2",)),
        ("Rear Bracket", ("RB",)), ("Front Bracket", ("FK",)), ("POST", ("POST",)), ("Inner Stand", ("IS",)), ("Outer Stand", ("OS",)),
        ("Outer Frame", ("OF",)), ("Inner Frame", ("IF",)), ("FRAME", ("FR",)),
    )
    extra = {"Block One": FaceRule("downstream flange", "D", "21, 22, 24"),
             "Panel One": FaceRule("left plate", "L", "12, 13, 17, 18")}
    return NameRules(tuple(ObjectRule(name, symbols, (*faces, extra[name]) if name in extra else faces)
                           for name, symbols in examples), PATTERN)


def leave_interrupted_update(root, path=None, *, replacement=b"new scans"):
    """Leave a project journal after a writer exits before publication finishes."""
    if path is None:
        path = root / "scans.json"
        path.write_bytes(b"prior scans")
    writer = """
from pathlib import Path
from cloudet.data.files import write_atomic
from cloudet.data.project_updates import project_update
import os, sys
path = Path(sys.argv[1])
with project_update(path.parent, (path,)):
    write_atomic(path, lambda handle: handle.write(bytes.fromhex(sys.argv[2])))
    os._exit(23)
"""
    result = subprocess.run([sys.executable, "-B", "-c", writer, str(path), replacement.hex()], check=False)
    assert result.returncode == 23
    return path
