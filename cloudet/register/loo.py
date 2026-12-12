"""The exact leave-one-out check of the adjustment in use (Check): each observation left out,
adjusted again, judged against that prediction, and saved with the adjustment ID."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.settings import RegistrationParams
from cloudet.data.files import capture_reads, project_writer
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.records import record_inputs
from cloudet.register.adjustment_observations import MarkerObservation
from cloudet.data.markers import STICKER_CLASS

from cloudet.data.checks import check_for_adjustment, leave_one_out_path
from cloudet.data.registration_files import load_registration, registration_dir, registration_provenance
from cloudet.register.adjustment_inputs import inputs_in_use
from cloudet.register.observation_prediction import ObservationPrediction, photo_point
from cloudet.register.registration_serialization import saved_test
from cloudet.data.formats import CHECK, TRANSFORMS, load_payload, store_payload

__all__ = [
    "leave_one_out",
    "load_leave_one_out",
]


# ---------------------------------------------------------------- the leave-one-out check (exact)
#
# Adjust saves each observation's test from the update formula (the observation left out with every
# weight kept: instant). The check adjusts again without each observation, variance components
# estimated again (an outlier inflates its kind's variance factor and so hides itself: without it, the
# factor is the others'), and compares the observation with that prediction.

def _block_diagonal(C: np.ndarray) -> bool:
    """Whether a 3N×3N covariance has no correlation between points."""
    off = np.array(C, dtype=np.float64)
    for i in range(off.shape[0] // 3):
        off[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = 0.0
    return not np.any(off)


def leave_one_out(root: str | Path, params: RegistrationParams, *,
                  kinds=("photogrammetry", "cones", "stickers", "edges"),
                  progress: Callable[[str, float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None, save: bool = True, name: str = ACTIVE_SOLUTION) -> dict | None:
    """The exact leave-one-out test of every observation of the adjustment in use (its settings and
    scans left out, :func:`in_use`): adjusted again without it, variance components estimated again.
    Returns {"adjustment_id", "photogrammetry": {point: test}, "observations": {"scan/marker": test},
    "edges": {"source/target": test}} (tests as saved: chi2, dof, p, level, "exact": true) and saves it;
    Returns None when cancelled. Specify a saved solution name to check it instead of the one in use."""
    root = Path(root)
    with capture_reads(include_missing=True) as records:
        doc = load_registration(root, name)
        if doc is None:
            raise ValueError("no registration to check (Adjust first)")
        provenance = registration_provenance(root, name)
        used, inp = inputs_in_use(root, params, name)
    adjustment_id = doc.get("adjustment_id")
    check_path = leave_one_out_path(root, adjustment_id) if save else None
    snapshot = InputSnapshot(root, records)
    if not inp.scans.matches_position_bindings(doc.get("device_positions")):
        raise ValueError("device positions changed since this solution was made (Adjust again)")
    snapshot.require(provenance, observations=doc.get("observation_versions"))
    out = _test_observations(inp, used, doc, kinds, progress, cancelled)
    if out is None:
        return None
    if save:
        with project_writer(root):
            if (load_registration(root, name) or {}).get("adjustment_id") != out["adjustment_id"]:
                raise ValueError("the registration changed during the check: its result is not saved")
            snapshot.require_current()
            store_payload(check_path, CHECK, out, root=root, inputs=record_inputs(root, records))
    return out


def _test_observations(inp, used, doc, kinds, progress, cancelled):
    full = inp.adjust(used)
    w0 = {k: c.weight_scale for k, c in full.classes.items()}
    # Restart from the full estimate and continue to estimate the same cone shifts.
    start = replace(inp.options(used), initial_weights=w0, initial_transforms=full.transforms,
                    shift_positions=tuple(full.cone_shifts) if used.cone_position_shifts else None)
    photo = inp.photogrammetry
    jobs = list(_testable_observations(inp, full, kinds))
    out = {"version": CHECK.version, "adjustment_id": doc.get("adjustment_id"),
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
            sub = replace(photo, names=tuple(photo.names[q] for q in keep),
                             markers=tuple(photo.markers[q] for q in keep), xyz=photo.xyz[keep],
                             covariance=photo.covariance[np.ix_(rows, rows)])
            what, key, rest = f"photogrammetry {r.name}", r.name, dict(photogrammetry=sub)
        else:
            o = inp.markers.observations[i]
            what, key = f"{o.scan}/{o.marker}", f"{o.scan}/{o.marker}"
            rest = dict(markers=replace(inp.markers, observations=inp.markers.observations[:i]
                                           + inp.markers.observations[i + 1:]))
        if progress is not None:
            progress(f"{what} left out", step / len(jobs))
        try:
            b = replace(inp, **rest).adjust(used, options=start)
        except ValueError:
            continue  # without it something is undetermined: not tested
        prediction = ObservationPrediction(b)
        if kind == "edges":
            t = prediction.overlap_test(e)
            if t is not None:
                out["edges"][key] = {**saved_test(t), "exact": True}
        elif kind == "photogrammetry":
            t = prediction.photo_test(r.marker, photo, j)
            if t is not None:
                out["photogrammetry"][key] = {**saved_test(t), "exact": True}
        else:
            point = None
            if photo is not None and o.marker in photo.markers:  # a sticker no other scan sees: its point predicts it
                j = photo.markers.index(o.marker)
                point = photo_point(photo, j)
            t = prediction.marker_test(by_obs[(o.scan, o.marker)], point)
            if t is not None:
                out["observations"][key] = {**saved_test(t), "exact": True}
    if progress is not None:
        progress("done", 1.0)
    return out


def _testable_observations(inputs, full, kinds):
    """Yield the testable rows of the adjustment in their original order."""
    photo = inputs.photogrammetry
    # Correlated photogrammetry points retain the grouped test from Adjust.
    if ("photogrammetry" in kinds and photo is not None and full.photogrammetry is not None
            and _block_diagonal(photo.covariance)):
        for index in range(len(full.photogrammetry.residuals)):
            yield "photogrammetry", index
    if inputs.markers is not None:
        testable = {(row.scan, row.marker) for row in full.observations if row.test is not None}
        for index, row in enumerate(inputs.markers.observations):
            if not row.use or row.scan not in full.transforms:
                continue
            kind = "stickers" if row.kind == STICKER_CLASS else "cones"
            if kind in kinds and (row.scan, row.marker) in testable:
                yield kind, index
    if "edges" in kinds:
        testable = {(row.source, row.target) for row in full.edges if row.test is not None}
        for index, row in enumerate(inputs.edges):
            if (row.source, row.target) in testable:
                yield "edges", index


def load_leave_one_out(root: str | Path, doc: dict | None, *, old: bool = False) -> dict | None:
    """Read the adjustment's Check, or mark the previous adjustment's Check as stale if requested."""
    if not doc:
        return None
    result = check_for_adjustment(root, doc.get("adjustment_id"))
    if result is not None or not old:
        return result
    try:
        previous = load_payload(registration_dir(root) / "previous" / "transforms.json", TRANSFORMS)
    except (OSError, ValueError):
        return None
    result = check_for_adjustment(root, previous.get("adjustment_id"))
    return {**result, "stale": True} if result is not None else None
