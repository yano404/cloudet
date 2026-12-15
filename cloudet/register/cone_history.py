"""Replay changes to the position of a recorded cone reading."""

from dataclasses import asdict, dataclass, replace

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.device_positions import position_update_paths
from cloudet.data.formats import MARKERS
from cloudet.data.markers import markers_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory
from cloudet.data.operations.operation_replay import replay_operations
from cloudet.data.operations.operation_updates import publish_operations, undo_operation
from cloudet.data.scans import load_scans, save_scans
from cloudet.register.position_history import MOVE_CONE_FILE, is_cone_file_move, restore_position_assignments
from cloudet.register.reference_points import load_reference_points, save_reference_points


@dataclass(frozen=True)
class ConePlacement:
    """The recorded scan and position of one cone reading."""

    marker: str
    scan: str
    position_id: str
    position: str = ""

    @classmethod
    def from_reading(cls, marker, reading):
        """Capture placement without including the reading's measured value or note."""
        return cls(marker, reading.scan, reading.position_id, "" if reading.position_id else reading.position)


def cone_move_values(history, readings):
    """Record the destination and any previously unrecorded placement for the readings moved."""
    seeds = _seed_placements(history)
    destinations, starting = {}, {}
    for marker, before, after in readings:
        identity = after.reading_id
        if identity in destinations:
            raise CalculationRefused("More than one cone reading has the same identity.")
        starting_place = ConePlacement.from_reading(marker, before)
        recorded = _replay_placement(history, identity, seeds.get(identity)) if history else None
        if starting_place != recorded:
            starting[identity] = asdict(starting_place)
        destinations[identity] = asdict(ConePlacement.from_reading(marker, after))
    return {"cone_placements": destinations, "input_cone_placements": starting}


def _seed_placements(history):
    seed = next((action for action in history.operations if action.kind == PROJECT_SEED), None) if history else None
    markers = seed.values.get("register", {}).get(MARKERS.name) if seed else None
    if markers is None:
        return {}
    return {row.reading_id: ConePlacement.from_reading(row.marker, row)
            for row in markers_from_payload("The starting cone observations", markers)
            if row.kind == "cone" and row.reading_id}


def _replay_placement(history, identity, baseline):
    moves = [action for action in history.operations
             if is_cone_file_move(action) and identity in action.values["cone_placements"]]
    for index in range(len(moves) - 1, -1, -1):
        starting = moves[index].values["input_cone_placements"].get(identity)
        if starting is not None:
            baseline = ConePlacement(**starting)
            moves = moves[index:]
            break
    included = {action.identity for action in moves}
    replay = history.for_replay(lambda action: action.identity in included)

    def move(_placement, action):
        return ConePlacement(**action.values["cone_placements"][identity])

    return replay_operations(baseline, replay, {MOVE_CONE_FILE: move}).state


def _placements_after_undo(undo):
    initial = _seed_placements(undo.history)
    before = undo.history.through(undo.original.identity)
    after = OperationHistory((*before.operations, undo.reversal))
    restored = {}
    for identity in undo.original.values["cone_placements"]:
        current = _replay_placement(before, identity, initial.get(identity))
        earlier = _replay_placement(after, identity, initial.get(identity))
        if current is None or earlier is None:
            raise CalculationRefused("The earlier cone-file placement could not be verified.")
        restored[identity] = current, earlier
    return restored


def _restore_readings(references, placements):
    pending = dict(placements)
    points = []
    for point in references.points:
        readings = []
        for reading in point.observations:
            placement = pending.pop(reading.reading_id, None)
            if placement is None and reading.reading_id in placements:
                raise CalculationRefused(f"More than one cone reading has the identity for {point.name}.")
            if placement is not None:
                current, earlier = placement
                if current != ConePlacement.from_reading(point.name, reading):
                    raise CalculationRefused(f"Cone {point.name} changed position outside the recorded operations.")
                reading = replace(reading, scan=earlier.scan, position_id=earlier.position_id, position=earlier.position)
            readings.append(reading)
        points.append(replace(point, observations=readings))
    if pending:
        raise CalculationRefused("A recorded cone reading is missing. Its previous placement was kept.")
    return replace(references, points=points)


def undo_cone_file_move(root, identity):
    """Restore the recorded cone placements and affected position events together."""
    with undo_operation(root, identity, is_cone_file_move) as undo:
        scans = load_scans(root)
        restored_scans = restore_position_assignments(undo, scans).with_scans(scans)
        state = load_reference_points(root)
        restored = _restore_readings(state.references, _placements_after_undo(undo))
        with publish_operations(root, undo.history, (undo.reversal,), position_update_paths(root)):
            save_reference_points(root, restored, based_on=state.based_on)
            save_scans(root, restored_scans)
