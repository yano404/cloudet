"""Registration serialization.

Load publication and photogrammetry diagnostics only for the solution record that uses them.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from cloudet.core.pose_uncertainty import symmetric_covariance
from cloudet.data.files import publish_generation
from cloudet.data.overlap_exclusions import exclusions_doc
from cloudet.data.registration_files import (
    ACTIVE_SOLUTION,
    covariance_path,
    perfect_photogrammetry_path,
    transforms_path,
)
from cloudet.register.adjustment_inputs import PHOTO_REFERENCE, observation_kinds
from cloudet.data.records import preserve_legacy_record
from cloudet.data.formats import TRANSFORMS, store_payload
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.register.results import RegistrationResult


def _vec(v, nd: int = 6) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(v).ravel()]


def saved_test(t) -> dict | None:
    """A leave-one-out test (:class:`cloudet.register.adjust.OutlierTest`) as saved."""
    return None if t is None else t.to_doc()


def registration_doc(res: RegistrationResult) -> dict:
    """The adjustment as ``transforms.json`` holds it (without its ``adjustment_id``, which a save gives): what a
    window shows of an adjustment not saved, and what :func:`save_registration` writes."""
    a = res.adjustment
    used = {(e.source, e.target): e for e in a.edges}
    doc = {
        "version": TRANSFORMS.version,
        "units": "mm",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": asdict(res.params),
        "origin": _vec(a.origin),
        "converged": bool(a.converged),
        "pose_converged": a.converged if a.pose_converged is None else a.pose_converged,
        "vce_status": a.vce_status,
        "iterations": int(a.iterations),
        **({"observation_versions": res.snapshot.observation_versions()} if res.snapshot is not None else {}),
        "sigma0_sq": None if a.sigma0_sq is None else float(a.sigma0_sq),
        "used_observations": observation_kinds(res.params),
        "excluded_scans": list(res.excluded),
        "excluded_edges": exclusions_doc(res.edge_exclusions),
        "reference": ({"kind": PHOTO_REFERENCE} if res.params.reference == PHOTO_REFERENCE else
                      {"kind": "scan", "scan": next((s for s, d in a.scans.items() if d.fixed), None)}),
        "transforms": {sid: [_vec(row, 9) for row in T] for sid, T in a.transforms.items()},
        "scans": {
            sid: {
                "fixed": bool(d.fixed),
                "hops": int(d.hops),
                "center": _vec(d.center, 3),
                "displacement_mm": _vec(d.displacement, 4),
                "rotation_urad": round(float(d.rotation_rad) * 1e6, 2),
                "translation_std_max_mm": round(float(d.translation_std_max_mm), 5),
                "translation_weak_direction": _vec(d.translation_weak_direction, 3),
                "rotation_std_max_urad": round(float(d.rotation_std_max_rad) * 1e6, 3),
            }
            for sid, d in a.scans.items()
        },
        "classes": {
            name: {field: (None if value is None else round(float(value), 6) if isinstance(value, float) else int(value))
                   for field, value in asdict(stats).items()}
            for name, stats in a.classes.items()
        },
        "edges": [
            {
                "source": p[0],
                "target": p[1],
                "used": ok,
                **({"reason": why} if why else {}),
                **(used[p].to_doc() if p in used else {}),
            }
            for p, (ok, why) in res.edge_status.items()
        ],
        "observations": [o.to_doc() for o in a.observations],
        "markers": {m: _vec(x, 5) for m, x in a.markers.items()},  # the estimated positions (common frame)
    }
    if a.photogrammetry is not None:
        doc["photogrammetry"] = a.photogrammetry.to_doc()
    if res.params.cone_position_shifts:
        doc["cone_shifts"] = a.cone_shifts
    if a.device_positions:
        doc["device_positions"] = a.device_positions
    return doc


def save_registration(root: str | Path, res: RegistrationResult, *, name: str = ACTIVE_SOLUTION) -> Path:
    """Write ``transforms.json`` and ``covariance.npz`` (``name``: the
    ``_<name>`` pair kept for comparison; the registration in use is unchanged)."""
    root = Path(root)
    a = res.adjustment
    doc = registration_doc(res)
    # The covariance files first, transforms.json last: it commits them (one adjustment id in all;
    # readers across files refuse a mix left by a save cut short).
    from cloudet.register.photo_share import perfect_photogrammetry_covariance

    preserve_legacy_record(transforms_path(root, name), TRANSFORMS)
    doc["adjustment_id"] = uuid.uuid4().hex
    cov = covariance_path(root, name)
    tmp = cov.with_name(cov.name + ".tmp.npz")
    np.savez(
        tmp,
        covariance=symmetric_covariance(a.covariance),
        origin=a.origin,
        scan_ids=np.array(list(a.scan_columns), dtype=str),
        scan_columns=np.array(list(a.scan_columns.values()), dtype=np.int64),
        marker_ids=np.array(list(a.marker_columns), dtype=str),
        marker_columns=np.array(list(a.marker_columns.values()), dtype=np.int64),
        adjustment_id=np.array(doc["adjustment_id"]),
        # the photogrammetry points' covariance with the unknowns (rows as covariance) and as weighted
        photo_cross=a.photo_cross,
        photo_names=np.array(list(a.photo_names), dtype=str),
        photo_covariance=symmetric_covariance(a.photo_covariance),
    )
    publish_generation(((tmp, cov),))
    perfect_path = perfect_photogrammetry_path(root, name)
    perfect = perfect_photogrammetry_covariance(a)
    if perfect is None:
        perfect_path.unlink(missing_ok=True)  # it would belong to an earlier registration
    else:
        tmp = perfect_path.with_name(perfect_path.name + ".tmp.npz")
        np.savez(tmp, covariance=symmetric_covariance(perfect), origin=a.origin,
                 scan_ids=np.array(list(a.scan_columns), dtype=str),
                 scan_columns=np.array(list(a.scan_columns.values()), dtype=np.int64),
                 adjustment_id=np.array(doc["adjustment_id"]))
        publish_generation(((tmp, perfect_path),))
    path = store_payload(transforms_path(root, name), TRANSFORMS, doc, root=root, inputs=getattr(res, 'inputs', ()))
    return path
