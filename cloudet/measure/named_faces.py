"""Named faces of a multi-scan project: ``measure/faces.json``.

Measure refers to the planes fitted in Mark (Register's groups, ``scans/<id>/groups``) instead of
copying them; Measure's own groups (``measure/<id>/groups``) hold only faces Mark has not fitted.
A name gathers the planes that are one physical face, each as ``{scan, phase, group, plane_index}``
with a short fingerprint of the plane's values when it was added: a plane refitted (or removed)
in its phase since is said when the names are read (:func:`check_faces`), not silently used.

The file is written to a temporary name, flushed and synced, then renamed onto the old one (safe on
exFAT, where hard links are unavailable). GUI-independent; ``cloudet faces`` uses it, and
:func:`recipe_from_faces` makes the version-3 Reduce recipe of the names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np
from cloudet.core.se3 import rotate_vector
from cloudet.data.files import content_digest
from cloudet.data.group_refs import group_reference
from cloudet.data.formats import FACES, load_payload, store_payload


__all__ = ["FaceMember", "MemberCheck", "NamedFaces", "PHASES", "check_faces", "compare_members",
           "face_planes", "face_spec", "faces_path", "follow_names", "load_faces", "plane_fingerprint", "recipe_from_faces",
           "save_faces"]

FACES_VERSION = 2  # 2: "settings" per name (stage 2); version 1 files are read as names without settings
PHASES = ("register", "measure")
DEFAULT_FACE_SIGMA_MM = 0.085  # a named face's surface error unless set (D73)
DEFAULT_LLP = "position"  # how its LLP planes are used unless set: their position only (D74, report_stage2 §4)
DEFAULT_THICKNESS_MM = 0.285  # the stickers' thickness (D75)
DEFAULT_THICKNESS_SIGMA_MM = 0.02
SETTING_KEYS = ("stickers", "face_sigma_mm", "llp", "thickness_mm", "thickness_sigma_mm", "group",
                "excluded_scans", "planes")
# stage 4 (D91): "excluded_scans" — scans whose pick is left out of the face (their groups kept);
# "planes" — {"1": {"scans": [...], "stickers": [...]}, …}: the face's planes p1, p2… (plane_index k of each
# listed scan's Measure group of the name, refitted on a part of the face), with the stickers inside that part.
# Both optional: a file without them reads as before (p0 only, every scan).


def faces_path(root: str | Path) -> Path:
    return Path(root) / "measure" / "faces.json"


def plane_fingerprint(normal, d: float, n_points: int) -> str:
    """12 hex characters of the plane's values (normal to 1e-6, offset to 0.1 µm, point count)."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    k = int(np.argmax(np.abs(n)))
    if n[k] < 0:
        n, d = -n, -float(d)
    text = ",".join(f"{x:.6f}" for x in n) + f",{float(d):.4f},{int(n_points)}"
    return content_digest(text.encode("ascii"), algorithm="sha1")[:12]


@dataclass(frozen=True)
class FaceMember:
    scan: str
    phase: str
    group: str
    plane_index: int = 0
    fingerprint: str = ""
    group_id: int | None = field(default=None, compare=False)

    @property
    def key(self) -> tuple[str, str, str, int]:
        return (self.scan, self.phase, self.group, self.plane_index)

    @property
    def label(self) -> str:
        base = f"{self.scan}/{self.group}/p{self.plane_index}"
        return base if self.phase == "measure" else f"{self.phase}:{base}"

    def to_json(self) -> dict:
        return {"scan": self.scan, "phase": self.phase, "group": self.group, "plane_index": self.plane_index,
                "fingerprint": self.fingerprint,
                **({"group_id": self.group_id} if self.group_id is not None else {})}


@dataclass(frozen=True)
class NamedFaces:
    """Immutable: ``with_member`` / ``without_member`` / ``renamed`` return a new value."""

    faces: dict = field(default_factory=dict)  # name -> tuple[FaceMember, ...]
    settings: dict = field(default_factory=dict)  # name -> {stickers, face_sigma_mm, llp, thickness_mm, …} (stage 2)

    ids: dict = field(default_factory=dict, compare=False)

    def _face_id(self, name: str) -> str:
        return self.ids.get(name) or uuid5(NAMESPACE_URL, f"cloudet:named-face:{name}").hex

    def setting(self, name: str, key: str, default=None):
        return (self.settings.get(name) or {}).get(key, default)

    def with_settings(self, name: str, **values) -> "NamedFaces":
        bad = set(values) - set(SETTING_KEYS)
        if bad:
            raise ValueError(f"unknown face settings {sorted(bad)}")
        st = dict(self.settings)
        cur = {**(st.get(name) or {}), **{k: v for k, v in values.items() if v is not None}}
        for k, v in values.items():
            if v is None:
                cur.pop(k, None)
        st[name] = cur
        return NamedFaces(dict(self.faces), st, dict(self.ids))

    def _kept_settings(self, faces: dict) -> dict:
        return {n: v for n, v in self.settings.items() if n in faces and v}

    def names(self) -> list[str]:
        return sorted(self.faces)

    def name_of(self, key: tuple) -> str | None:
        return next((n for n, ms in self.faces.items() if any(m.key == key for m in ms)), None)

    def with_member(self, name: str, member: FaceMember) -> "NamedFaces":
        name = str(name).strip()
        if not name:
            raise ValueError("a face needs a name")
        other = self.name_of(member.key)
        if other is not None and other != name:
            raise ValueError(f"{member.label} is already in face {other!r}")
        faces = dict(self.faces)
        kept = tuple(m for m in faces.get(name, ()) if m.key != member.key)
        faces[name] = kept + (member,)
        return NamedFaces(faces, self._kept_settings(faces),
                          {n: self._face_id(n) if n in self.faces else uuid4().hex for n in faces})

    def without_member(self, name: str, key: tuple) -> "NamedFaces":
        faces = dict(self.faces)
        kept = tuple(m for m in faces.get(name, ()) if m.key != key)
        if kept or self.setting(name, "stickers"):  # a face with stickers stays without LLP planes
            faces[name] = kept
        else:
            faces.pop(name, None)
        return NamedFaces(faces, self._kept_settings(faces),
                          {n: self._face_id(n) if n in self.faces else uuid4().hex for n in faces})

    def without_name(self, name: str) -> "NamedFaces":
        faces = {n: ms for n, ms in self.faces.items() if n != name}
        return NamedFaces(faces, self._kept_settings(faces),
                          {n: self._face_id(n) if n in self.faces else uuid4().hex for n in faces})

    def renamed(self, old: str, new: str, *, groups: bool = False) -> "NamedFaces":
        """``old`` → ``new``, its settings with it; ``groups``: its Measure groups named ``old`` are renamed too
        (as the dock renames them)."""
        new = str(new).strip()
        if not new or new in self.faces:
            raise ValueError(f"cannot rename {old!r} to {new!r}")
        faces = {(new if n == old else n): ms for n, ms in self.faces.items()}
        if groups and new in faces:
            faces[new] = tuple(FaceMember(m.scan, m.phase, new, m.plane_index, m.fingerprint, m.group_id)
                               if m.phase == "measure" and m.group == old else m for m in faces[new])
        st = {(new if n == old else n): v for n, v in self.settings.items()}
        ids = {(new if n == old else n): self._face_id(n) for n in self.faces}
        return NamedFaces(faces, st, ids)

    def to_json(self) -> dict:
        out = {"version": FACES_VERSION, "faces": {n: [m.to_json() for m in self.faces[n]] for n in self.names()}}
        st = {n: dict(v) for n, v in sorted(self.settings.items()) if v and n in self.faces}
        if st:
            out["settings"] = st
        return out


def load_faces(root: str | Path) -> NamedFaces:
    path = faces_path(root)
    if not path.is_file():
        return NamedFaces()
    doc = load_payload(path, FACES)
    if int(doc.get("version", 1)) > FACES_VERSION:
        raise ValueError(f"{path}: unsupported version {doc.get('version')}")
    faces = {}
    groups = {}
    for name, members in (doc.get("faces") or {}).items():
        ms = []
        for m in members:
            if m.get("phase") not in PHASES:
                raise ValueError(f"{path}: face {name!r}: phase must be one of {PHASES}")
            gid, label = group_reference(root, m["scan"], m["phase"], m["group"], m.get("group_id"), cache=groups)
            ms.append(FaceMember(str(m["scan"]), str(m["phase"]), label, int(m.get("plane_index", 0)),
                                 str(m.get("fingerprint", "")), gid))
        if ms or (doc.get("settings") or {}).get(name, {}).get("stickers"):
            faces[str(name)] = tuple(ms)
    settings = {str(n): {k: v for k, v in (st or {}).items() if k in SETTING_KEYS}
                for n, st in (doc.get("settings") or {}).items() if str(n) in faces}
    for name, raw in (doc.get("settings") or {}).items():
        if name in settings and "delta_mm" in (raw or {}):
            settings[name].setdefault("face_sigma_mm", raw["delta_mm"])
    return NamedFaces(faces, settings, {name: face_id for name, face_id in doc.get("face_ids", {}).items()
                                       if name in faces})


def save_faces(root: str | Path, faces: NamedFaces) -> Path:
    """Save the chosen faces as one atomic and synced record."""
    doc = faces.to_json()
    groups = {}
    for members in doc["faces"].values():
        for m in members:
            gid, name = group_reference(root, m["scan"], m["phase"], m["group"], m.get("group_id"), cache=groups)
            if gid is not None:
                m.update(group_id=gid, group=name)
    doc["face_ids"] = {name: faces._face_id(name) for name in faces.faces}
    return store_payload(faces_path(root), FACES, doc, root=root)


# --------------------------------------------------------------------------- planes as they are now


def current_planes(root: str | Path, phases=PHASES, *, scans=None, with_points: bool = False, keys=None,
                   thin: int | None = None) -> dict:
    """Every fitted plane of the given phases (``scans``: of these scans only; ``keys``: only these
    (scan, phase, group, plane_index)), by (scan, phase, group, plane_index): the plane (scan frame) and its
    quality: inlier count, inlier fraction of the group, mad (µm), status, fingerprint (and, ``with_points``, its
    inlier points under "points"). ``thin``: the planes and points to show only (about ``thin`` points each, read
    without the rest of the group: :func:`~cloudet.measure.saved_faces.face_planes_shown`; its centre and corners of
    those points; the inlier fraction from the inlier list's length)."""
    from cloudet.data.group_files import scan_group_files
    from cloudet.measure.saved_faces import face_planes, face_planes_shown, scan_groups_dir
    from cloudet.data.scans import load_scans

    root = Path(root)
    want = None if keys is None else {tuple(k) for k in keys}
    out = {}
    for ph in phases:
        ph_keys = None if want is None else {(s, g, k) for s, p, g, k in want if p == ph and (scans is None or s in scans)}
        if ph_keys is not None and not ph_keys:
            continue
        ph_scans = scans if ph_keys is None else {s for s, _g, _k in ph_keys}
        groups = {}
        for s in load_scans(root).enabled():
            if ph_scans is not None and s.id not in ph_scans:
                continue
            found, _bad = scan_group_files(scan_groups_dir(root, s.id, ph).parent)
            for g in found:
                n_group = None
                if g.indices is not None:  # the group's point count, without reading its points
                    try:
                        n_group = int(np.load(g.indices, mmap_mode="r").shape[0])
                    except (OSError, ValueError):
                        n_group = None
                groups[(s.id, str(g.doc.get("name", f"G{g.doc.get('group_id')}")))] = (g.doc, n_group)
        if thin is None:
            got = [(p, pts, known, len(pts)) for p, pts, known in face_planes(root, ph, ph_scans)
                   if ph_keys is None or (p.scan, p.group, p.plane_index) in ph_keys]
        else:
            got = face_planes_shown(root, ph, ph_keys if ph_keys is not None else
                                    [(s, g, int(x.get("plane_index", i))) for (s, g), (doc, _n) in groups.items()
                                     for i, x in enumerate((doc.get("fit") or {}).get("planes") or [])], thin)
        for p, pts, known, n_in in got:
            doc, n_group = groups.get((p.scan, p.group), ({}, None))
            planes = (doc.get("fit") or {}).get("planes") or []
            entry = next((x for x in planes if int(x.get("plane_index", 0)) == p.plane_index), {})
            out[(p.scan, ph, p.group, p.plane_index)] = (p, {
                "n_points": p.n_points, "inliers_known": bool(known),
                "inlier_fraction": (n_in / n_group) if (known and n_group) else None,
                "mad_um": float(entry.get("mad_sigma_mm") or p.sigma_point_mm) * 1e3,
                "status": str(entry.get("status", "")),
                "fingerprint": plane_fingerprint(entry.get("normal", p.normal), float(entry.get("d", -(p.normal @ p.center))),
                                                 int(entry.get("n_points") or p.n_points)),
                **({"points": pts, "n_inliers": n_in} if with_points else {}),
            })
    return out


@dataclass(frozen=True)
class MemberCheck:
    member: FaceMember
    status: str  # ok | changed | missing
    quality: dict | None = None


def check_faces(faces: NamedFaces, planes: dict) -> dict[str, list[MemberCheck]]:
    """Each member against its plane as it is now: ``ok``, ``changed`` (refitted since it was added:
    another fingerprint) or ``missing`` (the group or plane is gone)."""
    out = {}
    for name in faces.names():
        rows = []
        for m in faces.faces[name]:
            hit = planes.get(m.key)
            if hit is None:
                rows.append(MemberCheck(m, "missing"))
                continue
            q = hit[1]
            rows.append(MemberCheck(m, "ok" if not m.fingerprint or m.fingerprint == q["fingerprint"] else "changed", q))
        out[name] = rows
    return out


def member_for(planes: dict, scan: str, phase: str, group: str, plane_index: int = 0) -> FaceMember:
    """A member for a plane as it is now (with its fingerprint)."""
    key = (scan, phase, group, int(plane_index))
    if key not in planes:
        raise KeyError(f"no fitted plane {plane_index} of group {group!r} in {scan} ({phase})")
    return FaceMember(scan, phase, group, int(plane_index), planes[key][1]["fingerprint"])


def compare_members(root: str | Path, faces: NamedFaces, name: str, planes: dict, *, params=None) -> list[dict]:
    """The planes of one name pairwise, in the registered frame: B's centre from A's plane along A's
    normal, n_A · (c_B − c_A) (µm), the angle, the predicted 1σ of that
    distance (scan connection and plane fit, as evaluate-faces) and their ratio."""
    from cloudet.data.store import load_settings
    from cloudet.core.pose_uncertainty import PlaneObservation, plane_pair_gap
    from cloudet.data.pose_files import load_pose_covariance

    params = params or load_settings(Path(root)).registration
    pose = load_pose_covariance(root)
    members = [m for m in faces.faces.get(name, ()) if m.key in planes and m.scan in pose.transforms]
    out = []
    for ma, mb in combinations(members, 2):
        pa, pb = planes[ma.key][0], planes[mb.key][0]
        oa = PlaneObservation(pa.scan, pa.normal, pa.center, n_points=pa.n_points, face_sigma_mm=params.face_sigma_mm,
                              sigma_point_mm=pa.sigma_point_mm)
        ob = PlaneObservation(pb.scan, pb.normal, pb.center, n_points=pb.n_points, face_sigma_mm=params.face_sigma_mm,
                              sigma_point_mm=pb.sigma_point_mm)
        # B's centre from A's plane along A's normal: n_A · (c_B − c_A), with its 1σ (B as the point side)
        g = plane_pair_gap(ob, oa, pose)
        na = rotate_vector(pose.transforms[pa.scan], pa.normal)
        nb = rotate_vector(pose.transforms[pb.scan], pb.normal)
        angle = float(np.degrees(np.arccos(min(1.0, abs(float(na @ nb))))))
        out.append({"a": ma.label, "b": mb.label, "diff_um": g.gap_mm * 1e3, "angle_deg": angle,
                    "sigma_um": g.sigma_mm * 1e3, "sigma_connection_um": g.sigma_pose_mm * 1e3,
                    "sigma_fit_um": g.sigma_fit_mm * 1e3,
                    "ratio": (g.gap_mm / g.sigma_mm) if g.sigma_mm > 0 else float("nan"),
                    "centre_distance_mm": float(np.linalg.norm(g.point_a - g.point_b))})
    return out


def face_planes(faces: NamedFaces, name: str) -> list[int]:
    """The plane numbers of a named face: 0 (its members as named) and those of its "planes" setting."""
    extra = sorted(int(k) for k in (faces.setting(name, "planes") or {}))
    return [0, *[k for k in extra if k > 0]]


def face_spec(faces: NamedFaces, name: str, plane: int = 0) -> dict:
    """A recipe face (version 3) that is the named face: by its name (``"face"``, followed when the name is
    picked again, :func:`follow_names`) and its members as they are now (``"scans"``, for a reader that does
    not know names). The scans of its "excluded_scans" setting are left out. ``plane`` k ≥ 1: its plane pk —
    the plane k of each scan's Measure group of the name listed for it, with the stickers listed for it
    (recorded as ``"plane": k``; stage 4, D91)."""
    if name not in faces.faces:
        raise KeyError(f"no face named {name!r}")
    plane = int(plane)
    out = set(faces.setting(name, "excluded_scans") or ())
    if plane == 0:
        members = [(m.scan, m.phase, m.group, m.plane_index) for m in faces.faces[name] if m.scan not in out]
        stickers = faces.setting(name, "stickers")
    else:
        rec = (faces.setting(name, "planes") or {}).get(str(plane))
        if rec is None:
            raise KeyError(f"face {name!r} has no plane p{plane}")
        own = {m.scan: m.group for m in faces.faces[name] if m.phase == "measure" and m.group == name}
        members = [(s, "measure", own[s], plane) for s in rec.get("scans") or () if s in own and s not in out]
        stickers = rec.get("stickers")
    spec = {"from": "group", "kind": "plane", "face": str(name),
            "scans": [{"scan": s, "phase": ph, "name": g, "plane_index": k} for s, ph, g, k in members],
            "face_sigma_mm": float(faces.setting(name, "face_sigma_mm", DEFAULT_FACE_SIGMA_MM)),
            "llp": str(faces.setting(name, "llp", DEFAULT_LLP))}
    ids = {(m.scan, m.phase, m.group): m.group_id for m in faces.faces[name] if m.group_id is not None}
    for member in spec["scans"]:
        key = member["scan"], member["phase"], member["name"]
        if key in ids:
            member["group_id"] = ids[key]
    if name in faces.ids:
        spec["face_id"] = faces.ids[name]
    if plane:
        spec["plane"] = plane
    if stickers:  # its photogrammetry plane (stage 2)
        spec["photogrammetry"] = {"points": list(stickers),
                                  "thickness_mm": float(faces.setting(name, "thickness_mm", DEFAULT_THICKNESS_MM)),
                                  "thickness_sigma_mm": float(faces.setting(name, "thickness_sigma_mm",
                                                                            DEFAULT_THICKNESS_SIGMA_MM))}
    return spec


def follow_names(root: str | Path, recipe: dict) -> tuple[dict, list[str]]:
    """``recipe`` (a copy) with each face that names a face (``"face"``) given that name's members as
    ``measure/faces.json`` has them now; returns it and the names whose members changed. A name no longer
    in faces.json keeps the members saved in the recipe (they are still read from their groups)."""
    import copy

    out = copy.deepcopy(recipe)
    faces = load_faces(root)
    changed = []
    names = {face_id: name for name, face_id in faces.ids.items()}
    for _alias, spec in (out.get("faces") or {}).items():
        if not isinstance(spec, dict):
            continue
        name = names.get(spec["face_id"]) if spec.get("face_id") else spec.get("face")
        if name not in faces.faces:
            continue
        try:
            fresh = face_spec(faces, name, int(spec.get("plane", 0)))
        except KeyError:  # that plane of the name is gone: kept as saved in the recipe
            continue
        keys = ("scans", "photogrammetry", "face_sigma_mm", "llp")
        if any(fresh.get(k) != spec.get(k) for k in keys):
            changed.append(str(name))
        spec["face"] = name
        spec.update({key: fresh[key] for key in ("face_id",) if key in fresh})
        spec.pop("scan", None)
        spec.pop("name", None)
        for k in keys:
            if k in fresh:
                spec[k] = fresh[k]
            else:
                spec.pop(k, None)
    return out, changed


def recipe_from_faces(faces: NamedFaces, names: list[str] | None = None) -> dict:
    """The version-3 Reduce recipe whose faces are the names (each a merge of its members)."""
    from cloudet.data.schema import MULTISCAN_RECIPE_VERSION

    names = faces.names() if names is None else list(names)
    missing = [n for n in names if n not in faces.faces]
    if missing:
        raise KeyError(f"no face named {missing}")
    return {
        "version": MULTISCAN_RECIPE_VERSION, "units": "mm",
        "faces": {n: face_spec(faces, n) for n in names},
        "construct": [], "export": list(names),
    }
