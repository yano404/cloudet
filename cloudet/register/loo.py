"""The exact leave-one-out check of the adjustment in use (Check): each observation left out,
adjusted again, judged against that prediction, and saved with the adjustment ID."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.settings import RegistrationParams
from cloudet.data.files import capture_reads, project_writer
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.records import record_inputs
from cloudet.register.adjustment_types import AdjustmentCancelled

from cloudet.data.checks import check_for_adjustment, leave_one_out_path
from cloudet.data.registration_files import load_registration, registration_dir, registration_provenance
from cloudet.register.adjustment_inputs import inputs_in_use
from cloudet.register.check_refits import CheckRefits, refit_observations, testable_observations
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

def leave_one_out(root: str | Path, params: RegistrationParams, *,
                  kinds=("photogrammetry", "cones", "stickers", "edges"),
                  progress: Callable[[str, float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None, save: bool = True, name: str = ACTIVE_SOLUTION,
                  workers: int = 1, completed: Callable[[int, int], None] | None = None) -> dict | None:
    """The exact leave-one-out test of every observation of the adjustment in use (its settings and
    scans left out, :func:`in_use`): adjusted again without it, variance components estimated again.
    Returns {"adjustment_id", "photogrammetry": {point: test}, "observations": {"scan/marker": test},
    "edges": {"source/target": test}} (tests as saved: chi2, dof, p, level, "exact": true) and saves it;
    Returns None when cancelled. Specify a saved solution name to check it instead of the one in use.
    ``completed(done, total)`` counts finished refits, including rows that could not be tested."""
    root = Path(root)
    cancelled = cancelled or _nothing_cancelled
    if cancelled():
        return None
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
    try:
        out = _test_observations(inp, used, doc, kinds, progress, cancelled, workers, completed)
    except AdjustmentCancelled:
        return None
    if cancelled():
        return None
    if save:
        with project_writer(root):
            if (load_registration(root, name) or {}).get("adjustment_id") != out["adjustment_id"]:
                raise ValueError("the registration changed during the check: its result is not saved")
            snapshot.require_current()
            if cancelled():
                return None
            store_payload(check_path, CHECK, out, root=root, inputs=record_inputs(root, records))
    return out


def _nothing_cancelled():
    return False


def _test_observations(inputs, used, document, kinds, progress, cancelled, workers, completed):
    full = inputs.adjust(used, cancelled=cancelled)
    refits = CheckRefits.from_adjustment(inputs, used, full)
    omissions = list(testable_observations(inputs, full, kinds))

    def started(index, omission):
        if progress is not None:
            progress(f"{omission.label} left out", index / len(omissions))

    results = refit_observations(refits, omissions, workers=workers, cancelled=cancelled,
                                 started=started, completed=completed or _ignore_progress)
    output = {"version": CHECK.version, "adjustment_id": document.get("adjustment_id"),
              "adjustment_created": document.get("created"), "photogrammetry": {}, "observations": {}, "edges": {}}
    for omission, result in zip(omissions, results):
        if result is not None:
            output[omission.section][omission.key] = result
    if progress is not None:
        progress("done", 1.0)
    return output


def _ignore_progress(_done, _total):
    pass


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
