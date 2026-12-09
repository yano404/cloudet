"""The exact leave-one-out check of the adjustment in use (Check): each observation left out,
adjusted again, judged against that prediction; saved in ``leave_one_out.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from cloudet.data.store import RegistrationParams
from cloudet.data.files import capture_reads, project_writer
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.records import record_inputs
from cloudet.register.adjustment_observations import (
    EdgeObservation,
    MarkerObservation,
    PhotogrammetryObservations,
)
from cloudet.data.markers import STICKER_CLASS

from cloudet.data.registration_files import load_registration, registration_dir, registration_provenance
from cloudet.register.adjustment_inputs import inputs_in_use
from cloudet.register.results import saved_test
from cloudet.data.formats import CHECK, load_payload, store_payload

__all__ = [
    "LEAVE_ONE_OUT_FILE",
    "LEAVE_ONE_OUT_VERSION",
    "leave_one_out_path",
    "leave_one_out",
    "load_leave_one_out",
]


# ---------------------------------------------------------------- the leave-one-out check (exact)
#
# Adjust saves each observation's test from the update formula (the observation left out with every
# weight kept: instant). The check adjusts again without each observation, variance components
# estimated again (an outlier inflates its kind's variance factor and so hides itself: without it, the
# factor is the others'), and compares the observation with that prediction. Saved in
# leave_one_out.json with the adjustment's id: it belongs to that adjustment only.

LEAVE_ONE_OUT_FILE = "leave_one_out.json"
LEAVE_ONE_OUT_VERSION = 1


def leave_one_out_path(root: str | Path, name: str = "") -> Path:
    """``leave_one_out.json`` (the check of the adjustment in use), or ``leave_one_out_<name>.json`` of a kept
    adjustment (a run's)."""
    return registration_dir(root) / (f"leave_one_out_{name}.json" if name else LEAVE_ONE_OUT_FILE)


def _block_diagonal(C: np.ndarray) -> bool:
    """Whether a 3N×3N covariance has no correlation between points."""
    off = np.array(C, dtype=np.float64)
    for i in range(off.shape[0] // 3):
        off[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = 0.0
    return not np.any(off)


def leave_one_out(root: str | Path, params: RegistrationParams, *,
                  kinds=("photogrammetry", "cones", "stickers", "edges"),
                  progress: Callable[[str, float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None, save: bool = True, name: str = "") -> dict | None:
    """The exact leave-one-out test of every observation of the adjustment in use (its settings and
    scans left out, :func:`in_use`): adjusted again without it, variance components estimated again.
    Returns {"adjustment_id", "photogrammetry": {point: test}, "observations": {"scan/marker": test},
    "edges": {"source/target": test}} (tests as saved: chi2, dof, p, level, "exact": true) and saves it;
    None when cancelled. ``name``: a kept adjustment's (a run's ``transforms_<name>.json``) instead, its result
    saved in ``leave_one_out_<name>.json``."""
    from dataclasses import replace as dc_replace

    root = Path(root)
    with capture_reads(include_missing=True) as records:
        doc = load_registration(root, name)
        if doc is None:
            raise ValueError("no registration to check (Adjust first)")
        provenance = registration_provenance(root, name)
        used, inp = inputs_in_use(root, params, name)
    snapshot = InputSnapshot(root, records)
    if not inp.scans.matches_position_bindings(doc.get("device_positions")):
        raise ValueError("device positions changed since this solution was made (Adjust again)")
    snapshot.require(provenance, observations=doc.get("observation_versions"))
    full = inp.adjust(used)
    w0 = {k: c.weight_scale for k, c in full.classes.items()}
    start = dict(initial_weights=w0, initial_transforms=full.transforms)  # the same answer, sooner
    if used.cone_position_shifts:
        start["shift_positions"] = tuple(full.cone_shifts)  # keep the model, re-estimate every shift
    testable = {(o.scan, o.marker) for o in full.observations if o.test is not None}
    photo = inp.photogrammetry
    jobs = []
    # with correlated points, leaving one out is not the group test: those keep Adjust's (Baarda's) test
    if ("photogrammetry" in kinds and photo is not None and full.photogrammetry is not None
            and _block_diagonal(photo.covariance)):
        jobs += [("photogrammetry", i) for i, r in enumerate(full.photogrammetry.residuals)]
    if inp.markers is not None:
        for i, o in enumerate(inp.markers.observations):
            if not o.use or o.scan not in full.transforms:
                continue
            k = "stickers" if o.kind == STICKER_CLASS else "cones"
            if k in kinds and (o.scan, o.marker) in testable:  # nothing else checks the others
                jobs.append((k, i))
    if "edges" in kinds:
        tested_edges = {(e.source, e.target) for e in full.edges if e.test is not None}
        jobs += [("edges", i) for i, e in enumerate(inp.edges) if (e.source, e.target) in tested_edges]
    out = {"version": LEAVE_ONE_OUT_VERSION, "adjustment_id": doc.get("adjustment_id"),
           "adjustment_created": doc.get("created"), "photogrammetry": {}, "observations": {}, "edges": {}}
    by_obs = {(k.scan, k.marker): k for k in full.kinds if isinstance(k, MarkerObservation)}
    for step, (kind, i) in enumerate(jobs):
        if cancelled is not None and cancelled():
            return None
        if kind == "edges":
            e = inp.edges[i]
            what, key, rest = f"edge {e.source}–{e.target}", f"{e.source}/{e.target}", dict(edges=inp.edges[:i] + inp.edges[i + 1:])
        elif kind == "photogrammetry":
            r = full.photogrammetry.residuals[i]
            j = photo.names.index(r.name)
            keep = [q for q in range(len(photo.names)) if q != j]
            rows = [3 * q + c for q in keep for c in range(3)]
            sub = dc_replace(photo, names=tuple(photo.names[q] for q in keep),
                             markers=tuple(photo.markers[q] for q in keep), xyz=photo.xyz[keep],
                             covariance=photo.covariance[np.ix_(rows, rows)])
            what, key, rest = f"photogrammetry {r.name}", r.name, dict(photogrammetry=sub)
        else:
            o = inp.markers.observations[i]
            what, key = f"{o.scan}/{o.marker}", f"{o.scan}/{o.marker}"
            rest = dict(markers=dc_replace(inp.markers, observations=inp.markers.observations[:i]
                                           + inp.markers.observations[i + 1:]))
        if progress is not None:
            progress(f"{what} left out", step / len(jobs))
        try:
            b = dc_replace(inp, **rest).adjust(used, **start)
        except ValueError:
            continue  # without it something is undetermined: not tested
        scales = {k: c.weight_scale for k, c in b.classes.items()}
        b_photo = next((k for k in b.kinds if isinstance(k, PhotogrammetryObservations) and k.k), None)
        if kind == "edges":
            t = EdgeObservation(e).prediction_test(b.solution, scales.get("edges", 1.0))
            if t is not None:
                out["edges"][key] = {**saved_test(t), "exact": True}
        elif kind == "photogrammetry":
            if b_photo is None:
                continue
            t = b_photo.point_prediction_test(b.solution, r.marker, photo.xyz[j],
                                              photo.covariance[3 * j : 3 * j + 3, 3 * j : 3 * j + 3],
                                              scales.get("photogrammetry", 1.0))
            if t is not None:
                out["photogrammetry"][key] = {**saved_test(t), "exact": True}
        else:
            point = None
            if photo is not None and o.marker in photo.markers:  # a sticker no other scan sees: its point predicts it
                j = photo.markers.index(o.marker)
                point = (photo.xyz[j], photo.covariance[3 * j : 3 * j + 3, 3 * j : 3 * j + 3])
            t = by_obs[(o.scan, o.marker)].prediction_test(b.solution, scales, b_photo, point)
            if t is not None:
                out["observations"][key] = {**saved_test(t), "exact": True}
    if progress is not None:
        progress("done", 1.0)
    if save:
        with project_writer(root):
            if (load_registration(root, name) or {}).get("adjustment_id") != out["adjustment_id"]:
                raise ValueError("the registration changed during the check: its result is not saved")
            snapshot.require_current()
            store_payload(leave_one_out_path(root, name), CHECK, out, root=root, inputs=record_inputs(root, records))
    return out


def load_leave_one_out(root: str | Path, doc: dict | None, *, old: bool = False) -> dict | None:
    """The saved exact check of the adjustment ``doc`` (None when there is none, or it is another's).
    With ``old``, also another adjustment's check, marked ``"stale": True`` (shown as old, never as
    the adjustment's own: v2.3 E)."""
    path = leave_one_out_path(root)
    if doc is None or not path.is_file():
        return None
    try:
        res = load_payload(path, CHECK)
    except (OSError, ValueError):
        return None
    if not isinstance(res, dict) or res.get("version") != LEAVE_ONE_OUT_VERSION:
        return None
    if res.get("adjustment_id") == doc.get("adjustment_id"):
        return res
    return {**res, "stale": True} if old else None
