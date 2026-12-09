"""Resolve scan and face references into reduction observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.measure.multiscan_model import MultiScanModel

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from cloudet.core.se3 import transform_rows
from cloudet.measure.saved_faces import FacePlane
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.files import file_digest_if_readable as source_digest


def _pick_checks(model: "MultiScanModel", alias: str, resolved: list, pose: PoseCovariance) -> dict:
    """Each scan's pick of ``alias`` checked for points of something else (registration.pick_check):
    against the photogrammetry face plane when the face has one, else against the bulk of its own points."""
    from cloudet.measure.pick_check import pick_check

    plane = None
    if alias in model.gls and alias in model.photo:
        g, ph = model.gls[alias], model.photo[alias]
        th = g["photo_gain"] @ ((ph.points - g["a"]) @ g["n0"])
        n = g["n0"] - th[1] * g["eu"] - th[2] * g["ev"]
        plane = (n, g["a"] + (th[0] - ph.thickness_mm) * g["n0"])
    out = {}
    for r in resolved:
        T = pose.transforms.get(r.face.scan)
        if T is None or r.points is None:
            continue
        X = transform_rows(T, np.asarray(r.points, dtype=np.float64))
        out[r.face.scan] = pick_check(X, plane=plane)
    return out


def scan_face_specs(recipe: dict) -> dict[str, list[dict]] | None:
    """The faces of ``recipe`` that name scans, as ``{alias: [observation spec, ...]}``; None when
    no face names a scan (a single-scan recipe: unchanged path). Mixing faces with and without a
    scan, or naming a scan for a cylinder or circle, is an error."""
    faces = recipe.get("faces") or {}
    named = {a: s for a, s in faces.items() if isinstance(s, dict) and ("scan" in s or "scans" in s
                                                                      or s.get("photogrammetry"))}
    if not named:
        return None
    from cloudet.data.schema import MULTISCAN_RECIPE_VERSION

    if int(recipe.get("version", 1)) < MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"faces {sorted(named)} name scans: such a recipe is version {MULTISCAN_RECIPE_VERSION} "
                         f"(older cloudet must refuse it), not {recipe.get('version', 1)}")
    if len(named) != len(faces):
        plain = sorted(set(faces) - set(named))
        raise ValueError(f"faces {plain} name no scan while others do: in a multi-scan recipe every face names "
                         "its scan(s) (they are in the registered frame)")
    out: dict[str, list[dict]] = {}
    for alias, spec in named.items():
        kind = str(spec.get("kind", "plane")).lower()
        if kind not in ("", "plane", "face"):
            raise ValueError(f"faces.{alias}: only planes can name scans so far (kind={kind!r})")
        if "scan" in spec and "scans" in spec:
            raise ValueError(f"faces.{alias}: give scan or scans, not both")
        obs = [spec] if "scan" in spec else list(spec.get("scans") or [])
        if not obs and not spec.get("photogrammetry"):
            raise ValueError(f"faces.{alias}: scans is empty")
        parsed = []
        for k, o in enumerate(obs):
            if not isinstance(o, dict) or not o.get("scan"):
                raise ValueError(f"faces.{alias}: observation {k} needs a scan")
            if o.get("name") is None and o.get("group_id") is None:
                raise ValueError(f"faces.{alias}: observation {k} needs the group's name")
            ph = o.get("phase")
            if ph is not None and ph not in ("register", "measure"):
                raise ValueError(f"faces.{alias}: observation {k}: phase must be register or measure, not {ph!r}")
            parsed.append({"scan": str(o["scan"]), "name": str(o["name"]), "plane_index": int(o.get("plane_index", 0)),
                           "phase": ph, "group_id": o.get("group_id")})
        seen = [(p["scan"], p["phase"], p["group_id"] if p["group_id"] is not None else p["name"], p["plane_index"]) for p in parsed]
        if len(set(seen)) != len(seen):
            raise ValueError(f"faces.{alias}: an observation is listed twice")
        out[str(alias)] = parsed
    return out


@dataclass(frozen=True)
class FaceObservation:
    """One fitted plane with its inlier points, both in the scan frame."""

    face: FacePlane
    points: np.ndarray
    phase: str

    @property
    def key(self) -> str:
        """The source label, qualified by its phase outside Measure."""
        return self.face.label if self.phase == "measure" else f"{self.phase}:{self.face.label}"


def _resolve(root: Path, specs: dict[str, list[dict]], phase: str, unsaved: dict | None = None
             ) -> tuple[dict[str, list[FaceObservation]], dict]:
    """Each observation's fitted plane, from its phase's groups (``phase``: for observations naming
    none), by the single-scan rules: a group name used twice in a scan is refused, the plane is
    matched by its index; a plane without its inlier indices is refused (its centre, point count and
    lever arms would be the whole group's). ``unsaved``: (scan, phase, name, plane_index) → (FacePlane, inlier
    points) of planes not saved yet, taken instead of the groups on disk (Measure's Fit before Save All)."""
    from cloudet.data.group_files import scan_group_files
    from cloudet.measure.saved_faces import face_planes, scan_groups_dir

    for obs in specs.values():
        for o in obs:
            if o.get("phase") is None:
                o["phase"] = phase
    unsaved = unsaved or {}
    def group_key(o):
        return o["group_id"] if o.get("group_id") is not None else o["name"]

    wanted = {(o["scan"], o["phase"], group_key(o)) for obs in specs.values() for o in obs
              if (o["scan"], o["phase"], o["name"], o["plane_index"]) not in unsaved}
    sources: dict[tuple[str, str, str], list[Path]] = {}
    unreadable: dict[tuple[str, str], list] = {}
    for scan, ph in {(s_, p_) for s_, p_, _n in wanted}:
        found, bad = scan_group_files(scan_groups_dir(root, scan, ph).parent)
        unreadable[(scan, ph)] = bad
        for g in found:
            sources.setdefault((scan, ph, str(g.doc.get("name", f"G{g.doc.get('group_id')}"))), []).append(g.source)
            sources[(scan, ph, g.gid)] = [g.source]
    for key in wanted:
        if len(sources.get(key, [])) > 1:
            raise ValueError(f"{key[0]} ({key[1]}) has {len(sources[key])} groups named {key[2]!r}: rename one")
    planes = {}
    for ph in {p_ for _s, p_, _n in wanted}:
        for p, pts, known in face_planes(root, ph):
            planes[(p.scan, ph, p.group, p.plane_index)] = (p, known, pts)
            if p.group_id is not None:
                planes[(p.scan, ph, p.group_id, p.plane_index)] = (p, known, pts)
    out: dict[str, list[FaceObservation]] = {}
    files = {}
    for alias, obs in specs.items():
        got = []
        for o in obs:
            mine = unsaved.get((o["scan"], o["phase"], o["name"], o["plane_index"]))
            if mine is not None:
                observation = FaceObservation(mine[0], mine[1], o["phase"])
                got.append(observation)
                files[observation.key] = ["(not saved)", None]
                continue
            hit = planes.get((o["scan"], o["phase"], group_key(o), o["plane_index"]))
            if hit is None:
                bad = unreadable.get((o["scan"], o["phase"]))
                why = f"; {len(bad)} group file(s) of {o['scan']} cannot be read" if bad else ""
                raise KeyError(f"faces.{alias}: no fitted plane {o['plane_index']} of group {o['name']!r} "
                               f"in {o['scan']} ({o['phase']}){why}")
            if not hit[1]:
                raise ValueError(f"faces.{alias}: {hit[0].label} has no inlier indices (fit it again)")
            observation = FaceObservation(hit[0], hit[2], o["phase"])
            got.append(observation)
            path = sources[(o["scan"], o["phase"], group_key(o))][0]
            files[observation.key] = [str(path.relative_to(root)), source_digest(path)]
        out[alias] = got
    return out, files
