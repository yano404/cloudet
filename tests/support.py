"""Helpers the tests share and cloudet does not use: a group writer for fixtures, short readers, an
in-memory repository, and the GLS merge of planes the reduction is checked against.

``tests/`` is on the path: ``from support import save_group``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from cloudet.core.picking import PickParams
from cloudet.data.group_files import commit_groups, recover, scan_group_docs, scan_group_files, warn_unreadable
from cloudet.mark.group_model import Group, GroupSummary, LoadedScan
from cloudet.data.group_storage import group_files_for_id, stage_group
from cloudet.register.adjust import Adjustment, PairEdge
from cloudet.data.layout import scan_dir
from cloudet.register.adjustment_observations import EdgeObservation
from cloudet.mark.stickers import StickerCircle, circles_from_docs
from cloudet.core.pose_uncertainty import (
    PlaneObservation,
    PoseCovariance,
    RegisteredPlane,
    register_plane,
    scan_block,
    twist_jacobian_point,
)


def load_group_doc(project_dir: Path, group_id: int) -> dict | None:
    """Read a fixture's group document through the project reader."""
    files = group_files_for_id(project_dir, group_id)
    return None if files is None else files.doc


def load_group_docs(project_dir: str | Path) -> list[dict]:
    """Read the fixture's group documents after opening any pending update."""
    directory = Path(project_dir)
    recover(directory)
    docs, unreadable = scan_group_docs(directory)
    warn_unreadable(directory, unreadable)
    return docs


def read_project_json(path: Path) -> dict:
    """Read the domain payload for assertions about a project record or export."""
    from cloudet.data import formats
    from cloudet.data.records import RecordFormat, read_record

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


# --------------------------------------------------------------------------- a group on disk


def save_group(
    project_dir: str | Path,
    group_id: int,
    name: str,
    points: np.ndarray,
    indices: np.ndarray | None,
    coarse_plane: np.ndarray | None,
    clicked: np.ndarray | None,
    color: np.ndarray | None = None,
    detection: PickParams | None = None,
    fit_summary: dict | None = None,
) -> Path:
    """Write one group in ``project_dir/groups`` through cloudet's own writer (``stage_group`` and
    ``commit_groups``, as the model's repository does). Returns its json path."""

    def stage(stager) -> None:
        stage_group(stager.group(group_id), group_id, name, points, indices, coarse_plane, clicked,
                    color=color, detection=detection, fit_summary=fit_summary)

    commit_groups(Path(project_dir), stage, replaced={int(group_id)})
    return Path(project_dir) / "groups" / f"group_{int(group_id):03d}.json"


def load_inlier_indices(project_dir: str | Path, group_id: int, kind: str, index: int) -> np.ndarray | None:
    """The source-cloud indices one fit of a saved group used (``kind``: planes, circles)."""
    groups, _bad = scan_group_files(Path(project_dir))
    files = next((g for g in groups if g.gid == int(group_id)), None)
    path = None if files is None else files.inliers.get((kind, int(index)))
    return None if path is None else np.load(path)


def load_scan_docs(root: str | Path, scan_id: str) -> list[dict]:
    """The saved group documents for one scan."""
    directory = scan_dir(root, scan_id)
    return load_group_docs(directory) if (directory / "groups").is_dir() else []


def sticker_observations(project: str | Path, scan: str, *, select=None) -> list[StickerCircle]:
    """The circles saved in ``project``'s groups, as sticker circles of ``scan``."""
    return circles_from_docs(load_group_docs(project), scan, select=select)


def edge_prediction_test(b: Adjustment, edge: PairEdge, weight_scale: float = 1.0):
    """The edge's exact leave-one-out test against ``b``, an adjustment made without it."""
    if b.solution is None:
        raise ValueError("this adjustment keeps no solution to predict from")
    return EdgeObservation(edge).prediction_test(b.solution, weight_scale)


# --------------------------------------------------------------------------- the model without disk


@dataclass
class InMemoryRepository:
    """A ``ProjectModel`` repository that keeps the groups in memory and counts loads and saves."""

    data: dict[str, tuple[Group, ...]] = field(default_factory=dict)
    n_loads: int = 0
    n_saves: int = 0

    def load(self, sid: str) -> LoadedScan:
        self.n_loads += 1
        return LoadedScan(tuple(self.data.get(sid, ())))

    def peek(self, sid: str) -> list[GroupSummary]:
        return [GroupSummary.of(g) for g in self.data.get(sid, ())]

    def save(self, sid: str, groups: Sequence[Group], *, delete: Iterable[int] = ()) -> None:
        self.n_saves += 1
        gone = {int(i) for i in delete} | {g.id for g in groups}
        kept = [g for g in self.data.get(sid, ()) if g.id not in gone]
        self.data[sid] = tuple(sorted([*kept, *groups], key=lambda g: g.id))


# --------------------------------------------------------------------------- the GLS merge of one plane


def _offset_pose_jacobian(center_world, normal, origin) -> np.ndarray:
    """1×6 Jacobian of ``n · c_w`` w.r.t. the scan twist (``n`` held fixed)."""
    G = twist_jacobian_point(center_world, origin)
    return (np.asarray(normal, dtype=np.float64).reshape(3) @ G).reshape(1, 6)


def observation_offset_covariance(
    registered: list[RegisteredPlane],
    pose: PoseCovariance,
    normal: np.ndarray,
    *,
    include_cross: bool = True,
    include_fit: bool = True,
    include_pose: bool = True,
) -> np.ndarray:
    """Full covariance of the per-observation offsets ``o_i = n · c_i``."""
    m = len(registered)
    C = np.zeros((m, m))
    Js = [
        _offset_pose_jacobian(r.center, normal, pose.origin) if include_pose else np.zeros((1, 6))
        for r in registered
    ]
    for i, ri in enumerate(registered):
        if include_fit:
            C[i, i] += float(ri.fit_var_mm2)
        for j, rj in enumerate(registered):
            if not include_pose:
                continue
            Q = scan_block(pose, ri.scan, rj.scan, include_cross=include_cross)
            C[i, j] += float((Js[i] @ Q @ Js[j].T).item())
    # Numerical symmetry.
    return 0.5 * (C + C.T)


@dataclass(frozen=True)
class MergedPlane:
    """GLS-merged plane in the registered frame (offset along a common normal)."""

    normal: np.ndarray
    center: np.ndarray
    d: float
    offset: float
    offset_var_mm2: float
    offset_var_pose_mm2: float
    offset_var_fit_mm2: float
    observations: tuple[RegisteredPlane, ...]

    @property
    def offset_sigma_mm(self) -> float:
        return float(np.sqrt(max(self.offset_var_mm2, 0.0)))


def merge_planes(
    observations: list[PlaneObservation],
    pose: PoseCovariance,
    *,
    include_cross: bool = True,
    normal: np.ndarray | None = None,
) -> MergedPlane:
    """Merge several observations of the same physical plane (GLS), written apart from the reduction
    so the reduction's 1σ can be checked against it.

    Normals are mapped to the registered frame, sign-aligned, and averaged (or replaced by
    ``normal``). Offsets ``o_i = n · c_i`` are combined with the full covariance ``J C Jᵀ`` (pose
    cross-blocks included unless ``include_cross=False``) plus independent fit variances.
    """
    if not observations:
        raise ValueError("need at least one plane observation")
    registered = [register_plane(o, pose) for o in observations]
    if normal is None:
        ref = registered[0].normal
        acc = np.zeros(3)
        for r in registered:
            acc += r.normal if float(r.normal @ ref) >= 0.0 else -r.normal
        n = acc / np.linalg.norm(acc)
    else:
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        n = n / np.linalg.norm(n)

    offsets = np.array([float(n @ r.center) for r in registered], dtype=np.float64)
    C = observation_offset_covariance(registered, pose, n, include_cross=include_cross)
    C_pose = observation_offset_covariance(registered, pose, n, include_cross=include_cross, include_fit=False)
    C_fit = observation_offset_covariance(registered, pose, n, include_cross=include_cross, include_pose=False)

    # GLS: minimise (o - o*1)ᵀ W (o - o*1).
    try:
        W = np.linalg.inv(C)
    except np.linalg.LinAlgError:
        W = np.linalg.pinv(C)
    ones = np.ones(len(offsets))
    denom = float(ones @ W @ ones)
    if abs(denom) < 1e-30:
        raise ValueError("singular offset covariance in merge_planes")
    o_hat = float((ones @ W @ offsets) / denom)
    # The merged variance split into pose / fit parts with the same GLS weights.
    var_pose = float(ones @ W @ C_pose @ W @ ones) / (denom * denom)
    var_fit = float(ones @ W @ C_fit @ W @ ones) / (denom * denom)

    center = np.mean([r.center for r in registered], axis=0)
    center = center + (o_hat - float(n @ center)) * n  # on the merged plane
    return MergedPlane(
        normal=n,
        center=center,
        d=float(-o_hat),
        offset=o_hat,
        offset_var_mm2=float(1.0 / denom),
        offset_var_pose_mm2=float(max(var_pose, 0.0)),
        offset_var_fit_mm2=float(max(var_fit, 0.0)),
        observations=tuple(registered),
    )


def sample_name_rules():
    """Return naming rules for the synthetic photogrammetry points."""
    from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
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
