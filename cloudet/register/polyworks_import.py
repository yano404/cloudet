"""Confirm an import of observations and their position assignments together."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.device_positions import position_record_paths, position_update_paths
from cloudet.data.files import file_digest, project_writer, remove_file
from cloudet.data.markers import load_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_updates import publish_operations, undo_operation
from cloudet.data.records import edit_timestamp
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.operations.register_inputs import RegisterInput, register_input_action
from cloudet.data.scans import ScanSet, load_scans, save_scans, scans_path
from cloudet.register.polyworks_cones import apply_mappings, propose_polyworks_mappings
from cloudet.register.position_history import (
    IMPORT_CONES, cone_import_positions, is_cone_file_import, prepare_position_edit, restore_position_assignments,
)
from cloudet.register.reference_history import probe_action_values, restore_probe_readings
from cloudet.register.reference_points import apply_polyworks_cones, load_reference_points, save_reference_points


def _versions(root: Path) -> tuple[str | None, ...]:
    return tuple(file_digest(record) if record.is_file() else None for record in position_record_paths(root))


@dataclass(frozen=True)
class PolyWorksPreview:
    """The scan catalog and observed record versions from the import preview."""

    scans: ScanSet
    proposals: tuple
    versions: tuple[str | None, ...]


def preview_polyworks(root: str | Path, files) -> PolyWorksPreview:
    """Read the import choices against the recorded position catalogue."""
    root = Path(root)
    before = _versions(root)
    scans = load_scans(root)
    scans = scans if scans is not None else ScanSet()
    proposals = tuple(propose_polyworks_mappings(files, scans, load_markers(root) or ()))
    if _versions(root) != before:
        raise ValueError("Positions or observations changed while opening the import. Open Import… again.")
    return PolyWorksPreview(scans, proposals, before)


def save_polyworks_import(root: str | Path, preview: PolyWorksPreview, mappings, observations) -> None:
    """Persist the confirmed preview unless another writer changed the inputs."""
    root = Path(root)
    with project_writer(root):
        if preview.versions != _versions(root):
            raise ValueError("Positions or observations changed while previewing the import. Open Import… again.")
        decisions = ["default accepted" if (proposal.position, proposal.scan_ids) == (mapping.position, mapping.scan_ids)
                     and (not proposal.position_id or mapping.position_id == proposal.position_id) else "edited"
                     for proposal, mapping in zip(preview.proposals, mappings)]
        before = load_scans(root)
        scans, bound = apply_mappings(preview.scans, mappings, decisions=decisions)
        known = {position.id for position in preview.scans.positions}
        imports = [{"file": mapping.path.name, "position": mapping.position_id, "scans": list(mapping.scan_ids),
                    "decided_by": decision} for mapping, decision in zip(bound, decisions)]
        state = load_reference_points(root)
        edits = []
        refs = apply_polyworks_cones(state.references, observations, scans, probe_edits=edits)
        history = read_operation_history(root)
        created = tuple(f"position:{position.id}" for position in scans.positions if position.id not in known)
        probes, probe_inputs = probe_action_values(history, edits)
        values = {"files": imports, **cone_import_positions(before, scans), **probes}
        operation, _, inputs = prepare_position_edit(history, before, IMPORT_CONES, values=values, creates=created)
        additions = register_input_action({**inputs, RegisterInput.PROBES: probe_inputs})
        with publish_project_actions(root, (*additions, operation), position_update_paths(root)):
            timestamp = edit_timestamp()
            for proposal, mapping, position, decision in zip(preview.proposals, mappings, bound, decisions):
                refs.edits.append({"at": timestamp, "op": "assign PolyWorks file", "target": mapping.path.name,
                                   "before": {"position": proposal.position, "scans": list(proposal.scan_ids)},
                                   "after": {"position": mapping.position, "position_id": position.position_id,
                                             "scans": list(mapping.scan_ids), "decided_by": decision}})
            if scans != preview.scans:
                save_scans(root, scans)
            save_reference_points(root, refs, based_on=state.based_on)


def undo_polyworks_import(root, identity):
    """Restore the recorded positions and readings without reading the export again."""
    with undo_operation(root, identity, is_cone_file_import) as undo:
        restored, updated, references, version = polyworks_undo_values(
            root, undo.history, undo.original, restored_at=undo.reversal.created)
        with publish_operations(root, undo.history, (undo.reversal,), position_update_paths(root)):
            save_reference_points(root, references, based_on=version)
            if restored.exists or updated.scans or updated.positions:
                save_scans(root, updated)
            else:
                remove_file(scans_path(root))


def polyworks_undo_values(root, history, action, *, restored_at=None):
    """Check whether the imported positions and readings can still be restored together."""
    scans = load_scans(root)
    restored = restore_position_assignments(history, action, scans)
    updated = restored.with_scans(scans)
    state = load_reference_points(root)
    references = restore_probe_readings(history, action, state.references, restored_at=restored_at)
    _require_positions_unused(root, scans, updated, references)
    return restored, updated, references, state.based_on


def _require_positions_unused(root, scans, updated, references):
    removed = {position.id for position in scans.positions} - {position.id for position in updated.positions}
    if not removed:
        return
    markers = load_markers(root, scans=scans)
    stickers = (row for row in (*markers.observations, *markers.retired_stickers) if row.kind == "sticker") if markers else ()
    readings = (reading for point in references.points for reading in point.observations)
    if any(row.position_id in removed for row in (*readings, *stickers)):
        raise CalculationRefused("A cone or sticker still uses a position from this import.")
