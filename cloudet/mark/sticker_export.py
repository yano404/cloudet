"""Save Mark planes and publish their sticker observations."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from cloudet.data.files import capture_reads, project_reader, project_writer
from cloudet.data.sticker_export_status import pending_export_message, pending_scans, save_pending_scans
from cloudet.data.mark_planes.files import PartialCommit, scan_plane_docs
from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, STICKER_CLASS, load_markers, manual_digest, markers_path
from cloudet.data.photo_matches import matches_path
from cloudet.mark.plane_model import ProjectModel
from cloudet.mark.sticker_table import StickerTableRow, export_markers, sticker_table
from cloudet.mark.sticker_undo import StickerUndo
from cloudet.mark.stickers import StickerMerge


class ExportPreviewChanged(RuntimeError):
    """The approved preview no longer describes what is saved."""


@dataclass(frozen=True)
class StickerExportOptions:
    """Criteria for selecting stickers and their observation uncertainty."""

    diameter_mm: float | None
    include_warned: bool
    sigma_mm: float
    apply_sigma: bool = False


@dataclass(frozen=True)
class ExportInputs:
    """Saved plane generations and marker contents used for a preview."""

    planes: dict[str, str]
    markers: bytes | None
    pairs: bytes | None


@dataclass(frozen=True)
class StickerExport:
    """Sticker rows, proposed observations and the input files they describe."""

    rows: list[StickerTableRow]
    merged: StickerMerge
    inputs: ExportInputs
    saved_observations: MarkerSet | None


class StickerRecording:
    """Manage plane saves and subsequent sticker publication for a project."""

    def __init__(self, root: Path):
        self.root = root
        self.export_pending = bool(pending_export_message(root))
        self.undo = StickerUndo()

    def restore_edits(self, edits, apply):
        """Check the saved sticker rows before applying a Mark edit's inverse."""
        with project_reader(self.root):
            self.undo.restore(edits, load_markers(self.root) or MarkerSet(), apply)

    def save_planes(self, model: ProjectModel) -> list[str]:
        """Record which scans need export before saving their planes."""
        dirty_scans = model.dirty_sids()
        saved_scans = []
        if dirty_scans:
            with project_writer(self.root):
                for scan_id in dirty_scans:
                    model.check_point_source(scan_id)
                pending = pending_scans(self.root)
                for scan_id in dirty_scans:
                    changed = model.doc(scan_id).changed_plane_ids()
                    previous_generation = pending.get(scan_id)
                    generation = pending[scan_id] = uuid4().hex
                    save_pending_scans(self.root, pending)
                    self.export_pending = True
                    self.undo.pending_generation_changed(scan_id, previous_generation, generation)
                    try:
                        saved = model.save(scan_id)
                    except PartialCommit as error:
                        self.undo.planes_saved(scan_id, generation, error.committed | error.deleted)
                        raise
                    if saved:
                        saved_scans.append(scan_id)
                        self.undo.planes_saved(scan_id, generation, changed)
        self.export_pending = bool(pending_export_message(self.root))
        return saved_scans

    def preview(self, scan_ids: Sequence[str], options: StickerExportOptions) -> StickerExport:
        """Build an export from the saved planes, including any repairs."""
        with project_writer(self.root):
            planes = {scan_id: scan_plane_docs(scan_dir(self.root, scan_id), editable=True) for scan_id in scan_ids}
            with capture_reads(include_missing=True) as recorded:
                saved = load_markers(self.root)
            inputs = self._inputs(recorded[markers_path(self.root).resolve()])
            rows, merged = sticker_table(
                self.root, scan_ids, {scan_id: docs for scan_id, (docs, _) in planes.items()},
                unreadable={scan_id: bad for scan_id, (_, bad) in planes.items()},
                diameter_mm=options.diameter_mm,
                include_warned=options.include_warned,
                sigma_mm=options.sigma_mm,
                apply_sigma=options.apply_sigma,
                existing=saved,
                restore_observations=lambda previous, replaced: self.undo.previous(previous, inputs.planes, replaced),
            )
        return StickerExport(rows, merged, inputs, saved)

    def publish(self, preview: StickerExport) -> Path:
        """Write an approved preview if its saved inputs still match."""
        with project_writer(self.root):
            inputs = self._inputs(_bytes_or_none(markers_path(self.root)))
            if inputs != preview.inputs:
                raise ExportPreviewChanged(
                    "Mark planes, markers or photo pairs changed while preparing the sticker export. Retry the export."
                )
            merged = preview.merged
            manual = [obs for obs in merged.markers.observations if obs.kind != STICKER_CLASS]
            path = export_markers(self.root, merged, based_on=manual_digest(manual))
            after = load_markers(self.root) or MarkerSet()
            self.undo.published(inputs.planes, merged.replaced_scans, saved=preview.saved_observations or MarkerSet(),
                                effective=merged.previous_observations or MarkerSet(), after=after)
            remaining = {scan_id: generation for scan_id, generation in inputs.planes.items()
                         if scan_id not in merged.replaced_scans}
            if remaining != inputs.planes:
                save_pending_scans(self.root, remaining)
            self.export_pending = bool(remaining)
        return path

    def _inputs(self, marker_bytes) -> ExportInputs:
        return ExportInputs(pending_scans(self.root), marker_bytes, _bytes_or_none(matches_path(self.root)))


def _bytes_or_none(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
