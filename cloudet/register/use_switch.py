"""Save and undo an observation's use without replacing unrelated measurements."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date as calendar_date
from pathlib import Path

from cloudet.data.device_positions import cone_update_paths
from cloudet.data.files import file_digest, file_digest_if_present, json_digest, project_writer
from cloudet.data.markers import ChangedMeanwhile, MarkerSet, load_markers, markers_path, save_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_updates import publish_operations, undo_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.operations.register_inputs import recorded_observation_key
from cloudet.data.overlap_exclusions import (
    add_edge_exclusion, exclusions_path, load_edge_exclusions, overlap_exclusion, overlap_pair_label,
    remove_edge_exclusion, save_edge_exclusions,
)
from cloudet.data.records import previous_record_path
from cloudet.register.matching import change_project_match
from cloudet.register.observation_history import (
    ObservationChoice, is_observation_decision, record_observation_choice, restore_observation_choice,
)
from cloudet.register.reference_points import load_reference_points, save_reference_points


__all__ = ["set_note", "set_overlap_use", "set_use", "undo_observation"]


@dataclass(frozen=True)
class _DecisionInput:
    key: tuple
    choice: ObservationChoice
    source_version: str | None
    paths: tuple[Path, ...]
    store: Callable


def set_use(root: str | Path, key: tuple, use: bool, note: str = "") -> str:
    """Save the use check of a cone, sticker, overlap or paired photo point."""
    kind = key[0]
    note = str(note or "").strip()
    if kind == "overlap":
        scans = key[1:3]
        set_overlap_use(root, scans, use=use, note=note)
        label = overlap_pair_label(scans)
        return (f"overlap {label} used again" if use else
                f"overlap {label} left out" + (f" ({note})" if note else ""))
    if kind == "photo":
        change_project_match(root, "include" if use else "exclude", key[1], reason=note, reason_required=False)
        return f"photogrammetry {key[1]} " + ("used again" if use else "left out (its pair excluded)")
    return _change_point_choice(root, key, use=use, note=note or None)


def set_note(root: str | Path, key: tuple, note: str) -> str:
    """Save the reason given for a probe reading, sticker or excluded overlap."""
    kind = key[0]
    note = str(note).strip()
    if kind in ("cone", "sticker"):
        return _change_point_choice(root, key, use=None, note=note)
    if kind == "overlap":
        label = overlap_pair_label(key[1:3])
        with project_writer(root):
            decision = _overlap_input(root, key)
            if decision.choice.use:
                raise ValueError(f"the overlap {label} is used: a note is its reason when left out")
            _save_choice(root, decision, "note", replace(decision.choice, note=note))
        return f"overlap {label}: reason {note!r}"
    raise ValueError("this observation's note is set with its use (photogrammetry: the pair's note)")


def set_overlap_use(root, scans, *, use, note="", date=None, reason_required=False):
    """Record the decision to leave out or resume the pair in the next adjustment."""
    label = overlap_pair_label(scans)
    with project_writer(root):
        decision = _overlap_input(root, ("overlap", *scans))
        if use == decision.choice.use:
            state = "not recorded as left out" if use else "already recorded as left out"
            raise ValueError(f"the overlap {label} is {state}")
        if use:
            choice = ObservationChoice(True)
        else:
            excluded = overlap_exclusion(*decision.key[1:], note, date or calendar_date.today().isoformat(),
                                         reason_required=reason_required)
            choice = ObservationChoice(False, excluded.reason, excluded.date, excluded.extra)
        return _save_choice(root, decision, "use", choice)


def _change_point_choice(root, key, *, use, note):
    kind = key[0]
    with project_writer(root):
        decision = _decision_input(root, key)
        if kind == "sticker" and use is None and decision.choice.use:
            _, scan, marker = decision.key
            raise ValueError(f"sticker {marker} in {scan} is used: Mark's next export keeps a note only on a sticker set not "
                             "used (untick it to give its reason)")
        choice = ObservationChoice(decision.choice.use if use is None else bool(use),
                                   decision.choice.note if note is None else note)
        _save_choice(root, decision, "note" if use is None else "use", choice)
    return f"{kind} {decision.key[2]} in {decision.key[1]}: " + (
        "note saved" if use is None else "used" if use else "left out")


def _save_choice(root, decision, field, choice):
    if choice == decision.choice:
        return None
    history = read_operation_history(root)
    actions = record_observation_choice(history, decision.key, field, decision.choice, choice,
                                        source_version=decision.source_version)
    with publish_project_actions(root, actions, decision.paths):
        return decision.store(choice)


def undo_observation(root, identity):
    """Remove one decision from replay and publish the restored selection and note."""
    with undo_operation(root, identity, is_observation_decision) as undo:
        decision, choice = _previous_observation_choice(root, undo.history, undo.original)
        with publish_operations(root, undo.history, (undo.reversal,), decision.paths):
            decision.store(choice)


def check_observation_undo(root, history, action):
    """Check the saved measurement and choice without changing their values."""
    _previous_observation_choice(root, history, action)


def _previous_observation_choice(root, history, action):
    decision = _decision_input(root, recorded_observation_key(action))
    choice = restore_observation_choice(history, action, decision.key, decision.choice, decision.source_version)
    return decision, choice


def _decision_input(root, key):
    return _OBSERVATION_INPUTS[key[0]](root, key)


def _cone_input(root, key):
    _, scan, name, *reading_ids = key
    reading_id = reading_ids[0] if reading_ids else ""
    state = load_reference_points(root)
    matches = [reading for reading in state.references.point(name).observations
               if reading.scan == scan and (not reading_id or reading.reading_id == reading_id)]
    if len(matches) != 1:
        raise ValueError(f"Choose a single current reading of {name} in {scan}.")
    reading = matches[0]
    version = json_digest([reading.xyz, reading.position_id, reading.source])

    def store(choice):
        state.references.change_reading(name, scan, reading.reading_id, use=choice.use, note=choice.note)
        return save_reference_points(root, state.references, based_on=state.based_on)

    choice = ObservationChoice(reading.use, reading.note)
    return _DecisionInput(("cone", scan, name, reading.reading_id), choice, version, cone_update_paths(root), store)


def _sticker_input(root, key):
    _, scan, name = key
    path = markers_path(root)
    digest = file_digest_if_present(path)
    markers = load_markers(root)
    observations = () if markers is None else markers.observations
    index = next((index for index, row in enumerate(observations)
                  if row.kind == "sticker" and (row.scan, row.marker) == (scan, name)), None)
    if index is None:
        raise ValueError(f"no sticker {name} in {scan}")
    marker = observations[index]
    version = json_digest([marker.xyz, marker.face_xyz, marker.offset_mm, marker.plane_id, marker.circle_index])

    def store(choice):
        if choice.use and (not marker.has_dot_point() or marker.dot_point_error()):
            raise ValueError(f"sticker {name} in {scan} has no silver-dot point: it is read as not used whatever is "
                             "written (Mark: Measure marker points)")
        if file_digest(path) != digest:
            raise ChangedMeanwhile("markers.json changed while it was read (saved from another window?): nothing written")
        updated = list(observations)
        updated[index] = replace(marker, use=choice.use, note=choice.note)
        return save_markers(root, MarkerSet(updated, sigma_mm=markers.sigma_mm, retired_stickers=markers.retired_stickers))

    choice = ObservationChoice(marker.use, marker.note)
    return _DecisionInput(key, choice, version, (path, previous_record_path(path)), store)


def _overlap_input(root, key):
    pair = tuple(sorted(key[1:3]))
    current = load_edge_exclusions(root)
    excluded = next((row for row in current if row.scans == pair), None)
    before = ObservationChoice(True) if excluded is None else ObservationChoice(
        False, excluded.reason, excluded.date, excluded.extra)

    def store(choice):
        if choice.use:
            return remove_edge_exclusion(root, *pair)
        if excluded is None and not choice.extra:
            return add_edge_exclusion(root, *pair, choice.note, date=choice.date, reason_required=False)
        updated = overlap_exclusion(*pair, choice.note, choice.date, extra=choice.extra, reason_required=False)
        rows = [updated if row.scans == pair else row for row in current] if excluded is not None else [*current, updated]
        save_edge_exclusions(root, rows)
        return updated

    return _DecisionInput(("overlap", *pair), before, None, (exclusions_path(root),), store)


_OBSERVATION_INPUTS = {"cone": _cone_input, "sticker": _sticker_input, "overlap": _overlap_input}
