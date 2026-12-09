"""Confirm an import of observations and their position assignments together."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import file_digest, project_writer
from cloudet.data.markers import load_markers
from cloudet.data.objects import now
from cloudet.data.position_migration import migrate_positions, position_record_paths, read_position_catalog
from cloudet.data.project_updates import project_update
from cloudet.data.scans import ScanSet, load_scans, save_scans
from cloudet.register.polyworks_cones import apply_mappings, propose_polyworks_mappings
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
    """Read the import choices using the same legacy position links as Register."""
    root = Path(root)
    before = _versions(root)
    scans = read_position_catalog(root, load_scans(root))
    state = load_reference_points(root)
    if state.unfinished:
        raise ValueError("Finish the pending save in Edit table… before importing PolyWorks observations.")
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
        scans, bound = apply_mappings(preview.scans, mappings, decisions=decisions)
        with project_update(root, position_record_paths(root)):
            migrate_positions(root)
            state = load_reference_points(root)
            refs = apply_polyworks_cones(state.references, observations, scans)
            timestamp = now()
            for proposal, mapping, position, decision in zip(preview.proposals, mappings, bound, decisions):
                refs.edits.append({"at": timestamp, "op": "assign PolyWorks file", "target": mapping.path.name,
                                   "before": {"position": proposal.position, "scans": list(proposal.scan_ids)},
                                   "after": {"position": mapping.position, "position_id": position.position_id,
                                             "scans": list(mapping.scan_ids), "decided_by": decision}})
            if scans != preview.scans:
                save_scans(root, scans)
            save_reference_points(root, refs, based_on=state.based_on)
