"""Reduction across the scans of a multi-scan project, with 1σ.

A recipe face that names a scan (``"scan": id``) or several (``"scans": [...]``,
one physical face seen by each) is read from that scan's groups of a phase
(Measure by default) in the scan's frame, moved into the registered frame by
``transforms.json``, and the faces seen by several scans are merged (GLS with
the registration's pose covariance, cross-blocks included). The rest of the
recipe (construct, frame, measures) runs unchanged on those planes.

Every result gets a 1σ by linear propagation of

* the scan poses' posterior covariance (``covariance.npz``, its blocks between
  scans included): the **scan connection**;
* each observed face's offset error along its normal, σ_surface² + σ_point²/N (surface error is
  not reduced by the number of points): the **plane fit**;

and, when the registration uses photogrammetry, the **photogrammetry** share
of the connection (what a perfect photogrammetry would remove). The Jacobian
of every output with respect to the scan twists and the fit errors is taken
by central differences of the whole recipe; the two parts add up.

Face fits are never redone: a new registration only recomputes the
reduction. The result records which registration it used
(:func:`reduction_registration_stale`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from cloudet.core.plane_uncertainty import DEFAULT_MAX_TILT_REGIONS, face_tilt_covariance
from cloudet.core.plane import Plane
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.pose_files import (
    PoseSnapshot,
    load_pose_covariance,
    lone_scan,
    read_pose_snapshot,
)
from cloudet.data.files import file_digest_if_readable as source_digest
from cloudet.data.formats import load_payload
from cloudet.data.formats import load_cache
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs

__all__ = [
    "SIGN_OPS",
    "named_face_plane",
    "sign_dependent_faces",
    "FaceObservation",
    "ReductionInputs",
    "MultiScanModel",
    "Uncertainty",
    "reduction_registration_stale",
    "registration_record",
    "source_digest",
    "prepare_multiscan_inputs",
    "reduce_observations",
    "run_multiscan_reduction",
    "scan_face_specs",
    "suggest_face_merges",
]


from cloudet.measure.face_observations import (
    FaceObservation,
    _pick_checks,
    _resolve,
    scan_face_specs,
)
from cloudet.measure.multiscan_model import MultiScanModel, PhotoFace
from cloudet.measure.multiscan_propagation import (
    SIGN_OPS,
    Uncertainty,
    _layout,
    _outputs,
    _perp,
    _propagate,
    _session_for,
    _sigma_of,
    sign_dependent_faces,
)
from cloudet.measure.registration_provenance import (
    reduction_registration_stale,
    registration_record,
)


from cloudet.measure.merge_suggestions import (
    suggest_face_merges,
)
from cloudet.measure.overlap_uncertainty import _accepted_edge_pairs, _icp_overlap_warnings

PARTS = ("total", "connection", "fit")


def named_face_plane(root: str | Path, name: str, *, params=None, plane: int = 0) -> tuple[Plane, dict]:
    """The named face (``measure/faces.json``) as one registered-frame plane: its members merged by GLS with
    the registration's covariance (as a version-3 face with ``scans``), and its record with the 1σ.
    ``plane`` k ≥ 1: its plane pk."""
    from cloudet.data.schema import MULTISCAN_RECIPE_VERSION, plane_from_json
    from cloudet.measure.named_faces import face_spec, load_faces

    spec = face_spec(load_faces(root), name, plane)
    res = run_multiscan_reduction(root, {"version": MULTISCAN_RECIPE_VERSION, "units": "mm", "faces": {name: spec},
                                         "construct": [], "export": [name]}, params=params)
    rec = res.planes[name]
    return plane_from_json(rec), rec


CHI2_PROBABILITY = 0.999


def _saved_perfect_photogrammetry(root: Path, reg: dict, pose: PoseCovariance) -> tuple[PoseCovariance | None, str]:
    """The perfect-photogrammetry pose covariance saved with this registration, or None and why."""
    from cloudet.register.photo_share import load_perfect_photogrammetry_pose

    return load_perfect_photogrammetry_pose(root, reg, pose)


@dataclass(frozen=True)
class ReductionInputs:
    """Resolved observations and uncertainties for a geometry recipe.

    The keys of observations, face_sigmas and photo are the recipe's face IDs.
    The solver takes the same inputs for a saved fit and a fitted selection.
    """

    observations: dict[str, list[FaceObservation]]
    pose: PoseCovariance
    fixed: frozenset
    face_sigma_mm: float
    tilt_region_mm: float
    face_sigmas: dict[str, float]
    llp: dict
    photo: dict
    photo_cross: dict
    perfect: PoseCovariance | None
    source_project: str
    phase: str
    used: dict
    notes: list
    warnings: list


def _photo_faces(root: Path, fspecs: dict, faces: dict, reg: dict, pose: PoseCovariance, lone, *,
                 snapshot: PoseSnapshot | None = None) -> tuple:
    """The faces' photogrammetry planes (``"photogrammetry": {"points", "thickness_mm", "thickness_sigma_mm"}``
    in their spec): the points moved into the registered frame by the registration's similarity, with their
    covariance as the registration weighted them, and the poses' covariance with them (covariance.npz's
    ``photo_cross``; absent in an older file: none, said in the note)."""
    wanted = {a: s["photogrammetry"] for a, s in fspecs.items() if a in faces and isinstance(s, dict) and s.get("photogrammetry")}
    if not wanted:
        return {}, {}, ""
    from cloudet.data.photogrammetry import load_photogrammetry

    if lone is not None:
        raise ValueError("a photogrammetry plane needs a registration with the photogrammetry (none: one scan, "
                         "never registered)")
    pts = load_photogrammetry(root)
    if pts is None:
        raise FileNotFoundError("the recipe uses photogrammetry planes but the project has no photogrammetry")
    sim = (reg.get("photogrammetry") or {}).get("similarity")
    if sim is None:
        raise ValueError("the registration does not relate the photogrammetry to the scans (adjust with it)")
    if (reg.get("reference") or {}).get("kind") != "photogrammetry":
        # in another frame the points are moved by the estimated similarity, whose uncertainty (and its
        # covariance with the poses) the planes would leave out
        raise ValueError("photogrammetry planes need the registration in the photogrammetry frame (Adjust with the "
                         "reference: photogrammetry)")
    M = float(sim.get("scale", 1.0)) * np.asarray(sim["rotation"], dtype=np.float64)
    t = np.asarray(sim["translation"], dtype=np.float64)
    snapshot = snapshot if snapshot is not None else read_pose_snapshot(root)
    names_used, cross, cov_used = snapshot.photo_names, snapshot.photo_cross, snapshot.photo_covariance
    scale = float(((reg.get("classes") or {}).get("photogrammetry") or {}).get("weight_scale") or 1.0)
    out, xc = {}, {}
    for alias, ps in wanted.items():
        names = [str(n) for n in ps.get("points") or []]
        P, C = [], np.zeros((3 * len(names), 3 * len(names)))
        for j, name in enumerate(names):
            pt = pts.get(name)
            if pt is None:
                raise KeyError(f"faces.{alias}: no photogrammetry point {name!r}")
            P.append(M @ np.asarray(pt.xyz, dtype=np.float64) + t)
            if name in names_used:
                i = names_used.index(name)
                Cj = cov_used[3 * i:3 * i + 3, 3 * i:3 * i + 3]
                for sid, c in pose.scan_columns.items():
                    blk = cross[c:c + 6, 3 * i:3 * i + 3] @ M.T
                    if np.any(blk):
                        xc[(sid, name)] = blk
            else:  # not in the adjustment: as given, over the class's weight scale; independent of the poses
                Cj = pts.covariance_of(pt) / scale
            C[3 * j:3 * j + 3, 3 * j:3 * j + 3] = M @ Cj @ M.T
        from cloudet.measure.sticker_faces import outward_normal

        outward, source = outward_normal(root, names, pose.transforms), "stickers"
        if outward is None:  # not from the observations: from the detector's shape
            from cloudet.measure.sticker_faces import shape_outward

            reg_pts = {p.name: M @ np.asarray(p.xyz, dtype=np.float64) + t for p in pts.points}
            outward, source = shape_outward(names, reg_pts), "shape"
        thickness = float(ps.get("thickness_mm", 0.285))
        thickness_sigma = float(ps.get("thickness_sigma_mm", 0.02))
        if outward is None and (thickness or thickness_sigma):
            raise ValueError(f"faces.{alias}: none of its stickers is matched to an observed sticker and its detector "
                             "has no other face's stickers, so the side they stand out to is unknown: match them, "
                             "or leave the photogrammetry out")
        out[alias] = PhotoFace(tuple(names), np.asarray(P), C, thickness, thickness_sigma, outward, source)
    note = ("photogrammetry planes: the poses' covariance with their points included" if cross is not None else
            "photogrammetry planes: this registration has no covariance of the poses with the points (adjust "
            "again): taken as independent")
    return out, xc, note


def prepare_multiscan_inputs(root: Path, recipe: dict, observations: dict[str, list[FaceObservation]], *,
                             phase: str, params, face_sigma_mm: float, provenance: dict) -> ReductionInputs:
    """Read the registration and photo uncertainties for already resolved face observations."""
    faces = {alias: [r.face for r in records] for alias, records in observations.items()}
    lone = lone_scan(root)
    snapshot = None
    if lone is not None:
        reg = {"scans": {lone: {"fixed": True}}}
        pose = PoseCovariance(np.zeros((0, 0)), np.zeros(3), {}, {lone: np.eye(4)})
    else:
        snapshot = read_pose_snapshot(root)
        reg, pose = snapshot.registration, snapshot.pose
    fixed = frozenset(sid for sid, info in (reg.get("scans") or {}).items() if isinstance(info, dict) and info.get("fixed"))
    fspecs = recipe.get("faces") or {}
    deltas = {}
    for alias in faces:
        spec = fspecs.get(alias)
        if isinstance(spec, dict):
            sigma = spec.get("face_sigma_mm", spec.get("delta_mm"))
            if sigma is not None:
                deltas[alias] = float(sigma)
    llp = {a: str(fspecs[a]["llp"]) for a in faces if isinstance(fspecs.get(a), dict) and fspecs[a].get("llp")}
    photo, photo_cross, photo_note = _photo_faces(root, fspecs, faces, reg, pose, lone, snapshot=snapshot)
    notes = ([f"one scan ({lone}) and no registration: it is the frame, held fixed (transform the identity, "
              "no pose uncertainty)"] if lone is not None else [])
    if photo_note:
        notes.append(photo_note)
    shaped = sorted(a for a, ph in photo.items() if ph.outward_source == "shape")
    if shaped:
        notes.append("the stickers' outward side from the detector's shape (no matched sticker observation): "
                     + ", ".join(shaped))
    notes += ["1σ by linear propagation of the scan poses' covariance (with the blocks between scans) and each "
             "face's offset error σ_surface² + σ_point²/N along its normal; survey coordinates' 1σ are relative to the "
             "registration's fixed scan(s), aligned ones (when the recipe has a frame) to that frame",
             "plane fit: offset σ_surface² + σ_point²/N along the normal, and tilt from the face's regions (block_mm; "
             "their measured scatter, or surface error when too few to measure)"]
    perfect = None
    if (reg.get("photogrammetry") or {}).get("points"):
        perfect, why = _saved_perfect_photogrammetry(root, reg, pose)
        if why:
            notes.append(f"photogrammetry share not given: {why}")
    used = {"registration": registration_record(root), **({"lone_scan": lone} if lone is not None else {}), **provenance}
    warnings = _icp_overlap_warnings(root, params, observations, pose)
    return ReductionInputs(observations, pose, fixed, face_sigma_mm, float(params.icp_block_mm), deltas, llp,
                           photo, photo_cross, perfect, str(root.resolve()), phase, used, notes, warnings)


def _legacy_inputs(root: Path, recipe: dict, phase: str, params, unsaved) -> ReductionInputs:
    from cloudet.data.store import load_settings

    params = params or load_settings(root).registration
    specs = scan_face_specs(recipe)
    if specs is None:
        raise ValueError("no face of the recipe names a scan (use run_reduction for a single-scan project)")
    observations, groups = _resolve(root, specs, phase, unsaved)
    return prepare_multiscan_inputs(root, recipe, observations, phase=phase, params=params,
                                    face_sigma_mm=float(params.face_sigma_mm), provenance={"groups": groups})


def _fit_model(inputs: ReductionInputs, recipe: dict, *, include_cross, max_tilt_regions, include_photo_cross):
    faces = {alias: [r.face for r in records] for alias, records in inputs.observations.items()}
    tilts, tilt_info = {}, {}
    for alias, records in inputs.observations.items():
        for record in records:
            cov, info = face_tilt_covariance(record.points, record.face, region_mm=inputs.tilt_region_mm,
                                             face_sigma_mm=inputs.face_sigmas.get(alias, inputs.face_sigma_mm),
                                             max_regions=max_tilt_regions)
            tilts[id(record.face)], tilt_info[record.key] = cov, info
    model = MultiScanModel(inputs.pose, faces, inputs.face_sigma_mm, fixed=inputs.fixed, include_cross=include_cross,
                           tilts=tilts, sign_faces=sign_dependent_faces(recipe), deltas=inputs.face_sigmas,
                           llp=inputs.llp, photo=inputs.photo, photo_cross=inputs.photo_cross,
                           include_photo_cross=include_photo_cross)
    return model, tilt_info


def run_multiscan_reduction(root: str | Path, recipe: dict, *, phase: str = "measure", params=None,
                            include_cross: bool = True, model_out: list | None = None,
                            max_tilt_regions: int | None = DEFAULT_MAX_TILT_REGIONS, include_photo_cross: bool = True,
                            unsaved: dict | None = None):
    """Run ``recipe`` (faces naming scans) on the project's ``phase`` faces in the registered frame,
    with a 1σ per result. Returns a :class:`~cloudet.measure.reduction_session.ReductionResult` whose
    records carry ``sigma`` and whose ``uncertainty`` says what was used. Observations may name their
    phase (``"phase": "register"``: Mark's planes); ``phase`` is for those that do not. ``unsaved``: planes not
    saved yet, used instead of their groups on disk (:func:`_resolve`; Measure's Fit before Save All)."""
    from cloudet.measure.named_faces import follow_names

    root = Path(root)
    with capture_reads() as records:
        recipe, changed = follow_names(root, recipe)
        inputs = _legacy_inputs(root, recipe, phase, params, unsaved)
    if changed:
        inputs.notes.append("faces taken as named now (members or settings differ from the recipe's): " + ", ".join(changed))
    result = reduce_observations(recipe, inputs, include_cross=include_cross, model_out=model_out,
                                 max_tilt_regions=max_tilt_regions, include_photo_cross=include_photo_cross)
    result.inputs = record_inputs(root, records)
    return result


def reduce_observations(recipe: dict, inputs: ReductionInputs, *, include_cross: bool = True,
                        model_out: list | None = None, max_tilt_regions: int | None = DEFAULT_MAX_TILT_REGIONS,
                        include_photo_cross: bool = True):
    """Compute planes, construction and uncertainties from resolved observations."""
    from cloudet.measure.reduction_session import export_reduction_result

    model, tilt_info = _fit_model(inputs, recipe, include_cross=include_cross, max_tilt_regions=max_tilt_regions,
                                  include_photo_cross=include_photo_cross)
    resolved, faces = inputs.observations, model.faces
    warnings = list(inputs.warnings)
    if model_out is not None:
        model_out.append(model)
    records = {a: {"group_name": a, "group_id": -1, "plane_index": 0, "quality": {}} for a in faces}
    sess, unc, y0 = _propagate(recipe, model, records, inputs.perfect)
    result = export_reduction_result(sess, source_project=inputs.source_project, export=recipe.get("export"),
                                     aligned_frame=sess.rigid_frame())
    measures = {str(m["id"]): m for m in result.measures or []}
    for key, rows in unc.layout.rows.items():
        kind, eid = key
        if kind == "measure":
            m = measures[eid]
            m["sigma"] = _sigma_of(unc, key, float(m["value"]), str(m["op"]))
            continue
        sig = _sigma_of(unc, key)
        if kind == "plane":
            rec = dict(result.planes[eid])
            rec["sigma"] = {**sig, "reference_point": unc.layout.nominal[key][1].tolist()}
            if eid in faces:  # where the face comes from: these, not the record's group fields
                rec["group_id"], rec["group_name"] = None, None
                rec["observations"] = [{"scan": r.face.scan, "phase": r.phase, "group": r.face.group,
                                        "plane_index": r.face.plane_index, "n_points": r.face.n_points}
                                       for r in resolved[eid]]
                if eid in model.photo:
                    ph = model.photo[eid]
                    rec["photogrammetry"] = {"points": list(ph.names), "thickness_mm": ph.thickness_mm,
                                             "thickness_sigma_mm": ph.thickness_sigma_mm, "outward": ph.outward_source}
                rec["llp"] = (model.gls[eid]["mode"] if eid in model.gls else "full")  # as used (a fallback says full)
                rec["pick_check"] = _pick_checks(model, eid, resolved[eid], inputs.pose)
                for sid, pc in rec["pick_check"].items():
                    if pc["warn"]:
                        warnings.append(f"faces.{eid}: {sid}'s pick: {pc['why']}")
                rec["face_sigma_mm"] = float(model.deltas.get(eid, inputs.face_sigma_mm))
                if model.consistency.get(eid):
                    rec["merge"] = model.consistency[eid]
            result.planes[eid] = rec
        elif kind == "line":
            result.lines[eid] = {**result.lines[eid],
                                 "sigma": {**sig, "reference_point": unc.layout.nominal[key][0].tolist()}}
        elif kind == "point":
            result.points[eid] = {**result.points[eid], "sigma": sig}
        elif kind.startswith("aligned_") and result.aligned:
            group = {"aligned_point": "points", "aligned_plane": "planes", "aligned_line": "lines"}[kind]
            if eid in result.aligned.get(group, {}):
                if kind != "aligned_point":
                    ref = unc.layout.nominal[key][1 if kind == "aligned_plane" else 0]
                    sig = {**sig, "reference_point": np.asarray(ref).tolist()}
                result.aligned[group][eid] = {**result.aligned[group][eid], "sigma": sig}
    for alias, c in model.consistency.items():
        if alias in model.gls and not c.get("one_face", True):
            warnings.append(f"faces.{alias}: its planes disagree (χ² {c['chi2']:.1f} > {c['chi2_limit']:.1f} for "
                            f"{c['dof']} dof): not one face, or a σ too small (merged anyway; see its merge)")
    result.uncertainty = {
        **inputs.used,
        "phase": inputs.phase,
        "face_sigma_mm": inputs.face_sigma_mm,
        "face_tilts": tilt_info,
        "max_tilt_regions": max_tilt_regions,
        "photogrammetry": inputs.perfect is not None,
        "warnings": warnings,
        "notes": list(inputs.notes),
    }
    return result


def face_relation(root: str | Path, recipe: dict, a: str, b: str, *, phase: str = "measure", params=None,
                  max_tilt_regions: int | None = DEFAULT_MAX_TILT_REGIONS) -> dict:
    """The distance and angle between faces ``a`` and ``b`` of ``recipe`` with their 1σ, split as a
    reduction's are (scan connection, plane fit, photogrammetry share): the distance of B's plane from
    A's reference point (on A, along B's normal; µm) and the angle between their normals (degrees; its
    1σ from the relative tilt's two components, the larger)."""
    root = Path(root)
    from cloudet.measure.named_faces import follow_names

    recipe, _changed = follow_names(Path(root), recipe)
    inputs = _legacy_inputs(root, recipe, phase, params, None)
    model, _ = _fit_model(inputs, recipe, include_cross=True, max_tilt_regions=max_tilt_regions,
                           include_photo_cross=True)
    pA = model.ref_points[a]
    nA0, nB0 = model.normals[a], model.normals[b]
    u, v = _perp(nA0)

    def y(z):
        P = model.planes(z)
        A, B = P[a], P[b]
        na, da = (A.normal, A.d) if A.normal @ nA0 >= 0 else (-A.normal, -A.d)
        nb, db = (B.normal, B.d) if B.normal @ nB0 >= 0 else (-B.normal, -B.d)
        p = pA - (na @ pA + da) * na  # A's point nearest its reference point
        t = nb - (nb @ na) * na  # B's normal's part off A's
        return np.array([nb @ p + db, t @ u, t @ v])

    y0 = y(None)
    steps = model._steps()
    J = np.zeros((3, model.size))
    for k in range(model.size):
        dz = np.zeros(model.size)
        dz[k] = steps[k]
        J[:, k] = (y(dz) - y(-dz)) / (2 * steps[k])
    n0, n1 = model.n_pose, model.n_pose + model.n_fit
    Jx, Je, Jp = J[:, :n0], J[:, n0:n1], J[:, n1:]
    cov = {"connection": Jx @ model.pose_block() @ Jx.T, "fit": Je @ model.fit_block() @ Je.T}
    cov["total"] = cov["connection"] + cov["fit"]
    if model.n_photo:
        X = Jx @ model.cross_block() @ Jp.T
        cov["total"] = cov["total"] + Jp @ model.photo_block() @ Jp.T + X + X.T
    if inputs.perfect is not None:
        cov["photogrammetry"] = cov["connection"] - Jx @ model.pose_block(inputs.perfect) @ Jx.T
    nb = model.planes()[b].normal
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(nb @ nA0))))))
    out = {"distance_um": float(y0[0]) * 1e3, "angle_deg": angle, "notes": inputs.notes, "warnings": inputs.warnings}
    for part in ("total", "connection", "fit", "photogrammetry"):
        C = cov.get(part)
        out[f"distance_sigma_{part}_um"] = None if C is None else float(np.sqrt(max(C[0, 0], 0.0))) * 1e3
        out[f"angle_sigma_{part}_deg"] = (None if C is None else
                                          float(np.degrees(np.sqrt(max(np.linalg.eigvalsh(C[1:, 1:]).max(), 0.0)))))
    return out
