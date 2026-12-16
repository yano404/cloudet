"""Check a saved adjustment by leaving observations out of the fit."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Callable

from cloudet.data.adjustment_ids import open_covariance_archive, require_covariance_adjustment
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.data.settings import RegistrationParams, load_settings
from cloudet.data.files import capture_reads, project_writer
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.records import InvalidRecord, record_inputs
from cloudet.register.adjustment_types import AdjustmentCancelled

from cloudet.data.checks import check_for_adjustment, leave_one_out_path
from cloudet.data.registration_files import covariance_path, load_registration, registration_dir
from cloudet.register.adjustment_inputs import inputs_in_use
from cloudet.register.registration_serialization import saved_test
from cloudet.register.check_refits import (
    CheckRefits, RefitState, fixed_weight_tests, refit_observations, testable_observations,
)
from cloudet.data.formats import CHECK, TRANSFORMS, load_payload, store_payload

__all__ = [
    "leave_one_out",
    "load_leave_one_out",
    "CheckMode",
    "CheckOptions",
]

_REFIT_BELOW_P = 0.05  # Always refit this fixed-weight tail, even with narrower display thresholds.
_SECTIONS = ("photogrammetry", "observations", "edges")


class CheckMode(Enum):
    """Choose which observations require a full refit."""

    SCREEN = auto()
    EXACT = auto()


# ---------------------------------------------------------------- the leave-one-out check (exact)
#
# Adjust saves each observation's test from the update formula (the observation left out with every
# weight kept: instant). The check adjusts again without each observation, variance components
# estimated again (an outlier inflates its kind's variance factor and so hides itself: without it, the
# factor is the others'), and compares the observation with that prediction.

@dataclass(frozen=True)
class CheckOptions:
    """Select observation classes, the refit policy and how the result is saved."""

    kinds: tuple[str, ...] = ("photogrammetry", "cones", "stickers", "edges")
    save: bool = True
    workers: int = 1
    mode: CheckMode = CheckMode.EXACT


@dataclass(frozen=True)
class _CheckNotifications:
    """Report progress and let the caller interrupt refits."""

    progress: Callable[[str, float], None] | None
    cancelled: Callable[[], bool]
    completed: Callable[[int, int], None] | None


def leave_one_out(
    root: str | Path,
    params: RegistrationParams,
    *,
    kinds: tuple[str, ...] = CheckOptions.kinds,
    progress: Callable[[str, float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    save: bool = CheckOptions.save,
    name: str = ACTIVE_SOLUTION,
    workers: int = CheckOptions.workers,
    completed: Callable[[int, int], None] | None = None,
    mode: CheckMode = CheckOptions.mode,
    options: CheckOptions | None = None,
) -> dict | None:
    """Test a saved solution against its other observations.

    Screen mode preserves fixed-weight tests above the refit threshold. Exact
    mode refits every testable observation and re-estimates its weights. Each
    saved row records whether a refit was used. Cancellation returns None.
    ``completed(done, total)`` counts finished refits, including rows that could not be tested."""
    if options is None:
        options = CheckOptions(
            kinds=kinds,
            save=save,
            workers=workers,
            mode=mode,
        )
    root = Path(root)
    cancelled = cancelled or _nothing_cancelled
    if cancelled():
        return None
    with capture_reads(include_missing=True) as records:
        adjustment = load_registration(root, name)
        if adjustment is None:
            raise ValueError("no registration to check (Adjust first)")
        _require_check_covariance(root, name, adjustment)
        used, inputs = inputs_in_use(root, params, name)
        rules = load_settings(root).rules
    adjustment_id = adjustment.get("adjustment_id")
    check_path = leave_one_out_path(root, adjustment_id) if options.save else None
    snapshot = InputSnapshot(root, records)
    if not inputs.scans.matches_position_bindings(adjustment.get("device_positions")):
        raise ValueError("device positions changed since this solution was made (Adjust again)")
    snapshot.require_observations(adjustment.get("observation_versions"))
    previous = check_for_adjustment(root, adjustment_id) if options.mode is CheckMode.SCREEN else None
    notifications = _CheckNotifications(progress, cancelled, completed)
    try:
        checks = _test_observations(inputs, used, options, rules, previous, notifications)
        result = _check_document(adjustment, rules, checks)
        if progress is not None:
            progress("done", 1.0)
    except AdjustmentCancelled:
        return None
    if cancelled():
        return None
    if options.save:
        with project_writer(root):
            if (load_registration(root, name) or {}).get("adjustment_id") != result["adjustment_id"]:
                raise ValueError("the registration changed during the check: its result is not saved")
            _require_check_covariance(root, name, adjustment)
            snapshot.require_current()
            if cancelled():
                return None
            if options.mode is CheckMode.SCREEN:
                _carry_exact_rows(result, check_for_adjustment(root, adjustment_id), rules)
            store_payload(check_path, CHECK, result, root=root, inputs=record_inputs(root, records))
    return result


def _require_check_covariance(root, name, adjustment):
    path = covariance_path(root, name)
    try:
        with open_covariance_archive(path, path.name) as archive:
            require_covariance_adjustment(adjustment, archive, path.name)
    except OSError as error:
        raise InvalidRecord(f"{path.name}: cannot read the saved adjustment ID: {error}") from error


def _nothing_cancelled():
    return False


def _test_observations(inputs, used, options, rules, previous, notifications):
    full = inputs.adjust(used, cancelled=notifications.cancelled)
    omissions = tuple(testable_observations(inputs, full, options.kinds))
    selected, retained = _check_plan(full, omissions, options.mode, rules, previous)
    refits = CheckRefits.from_adjustment(inputs, used, full)

    def started(index, omission):
        if notifications.progress is not None:
            notifications.progress(f"{omission.label} left out", index / len(selected))

    results = refit_observations(
        refits, selected, workers=options.workers, cancelled=notifications.cancelled,
        started=started, completed=notifications.completed or _ignore_progress,
    )
    checks = dict(retained)
    for omission, outcome in zip(selected, results):
        row = {"refit_state": outcome.state.value, "exact": outcome.test is not None}
        if outcome.test is not None:
            row.update(saved_test(outcome.test, rules))
        checks[omission] = row
    return {omission: checks[omission] for omission in omissions}


def _check_document(document, rules, checks):
    output = {"version": CHECK.version, "adjustment_id": document.get("adjustment_id"),
              "adjustment_created": document.get("created"),
              "thresholds": {"strong_p": rules.strong_p, "suspect_p": rules.suspect_p},
              "photogrammetry": {}, "observations": {}, "edges": {}}
    for omission, row in checks.items():
        output[omission.section][omission.key] = row
    return output


def _check_plan(adjustment, omissions, mode, rules, previous):
    """Select exact refits after accounting for saved and fixed-weight tests."""
    if mode is CheckMode.EXACT:
        return omissions, {}
    weights = fixed_weight_tests(adjustment)
    previous = previous or {}
    cutoff = max(_REFIT_BELOW_P, rules.suspect_p)
    selected, retained = [], {}
    for omission in omissions:
        section, key = omission.section, omission.key
        saved = previous.get(section, {}).get(key)
        test = weights.get((section, key))
        if _recorded_refit(saved):
            retained[omission] = _reclassify(saved, rules)
        elif test is not None and test.p >= cutoff:
            retained[omission] = {**saved_test(test, rules), "exact": False}
        else:
            selected.append(omission)
    return tuple(selected), retained


def _carry_exact_rows(output, previous, rules):
    """Retain the exact rows that exist when publication acquires the writer lock."""
    previous = previous or {}
    for section in _SECTIONS:
        output[section].update({key: _reclassify(row, rules) for key, row in previous.get(section, {}).items()
                                if _recorded_refit(row)})


def _recorded_refit(row):
    return row and row.get("refit_state") in tuple(RefitState)


def _reclassify(row, rules):
    return {**row, "level": rules.test_level(row["p"])} if "p" in row else row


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
