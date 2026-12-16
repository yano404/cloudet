"""Read and publish the editable planes saved for each scan."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
import numpy as np
from cloudet.core.plyio import vertex_row_indices
from cloudet.data.files import FileVersion, reserve_number
from cloudet.data.mark_planes.files import commit_planes, scan_plane_files, warn_unreadable
from cloudet.data.mark_planes.fits import load_plane_fit
from cloudet.data.mark_planes.paths import parse_name, planes_dir
from cloudet.data.mark_planes.storage import load_plane_indices, stage_plane
from cloudet.data.manifest import SourceInfo, save_manifest
from cloudet.data.layout import scan_dir
from cloudet.data.osfiles import list_dir
from cloudet.mark.plane_state import (PlaneRegion, PlaneSummary, LoadedScan, log, thaw)


class PlaneRepository(Protocol):
    def load(self, sid: str) -> LoadedScan:
        """Read editable planes and record failures by plane ID."""
        ...

    def peek(self, sid: str) -> list[PlaneSummary]:
        """Read only the description of each plane needed for display."""
        ...

    def save(self, sid: str, planes: Sequence[PlaneRegion], *, delete: Iterable[int] = ()) -> None:
        """Write ``planes`` (new or changed) and remove the planes ``delete``; leave every other plane alone."""


_PlaneDirectoryVersion = tuple[FileVersion | None, tuple[tuple[str, FileVersion], ...]]


def _dir_signature(directory: Path) -> _PlaneDirectoryVersion | None:
    """Identify a stable set of saved plane and attachment files."""
    try:
        version = FileVersion.from_stat(directory.stat())
    except FileNotFoundError:
        return None, ()
    except OSError:
        return None
    try:
        entries = tuple(
            (path.name, FileVersion.from_stat(path.stat()))
            for path in list_dir(directory) if parse_name(path.name) is not None
        )
    except OSError:
        return None
    return (version, entries) if FileVersion.at_path(directory) == version else None


@dataclass(frozen=True)
class _SavedPlanePreview:
    """Keep the plane summaries and read failures from one directory state."""

    signature: _PlaneDirectoryVersion | None
    summaries: tuple[PlaneSummary, ...]
    unreadable: dict[int, str]


@dataclass
class DiskPlaneRepository:
    """Read saved planes and publish individual edits to a scan.

    Publishing affects only the supplied plane IDs. The scan points supply
    each changed plane's attachment. Source information and detection settings
    let the repository update the scan manifest after publishing.
    """

    root: Path
    points_for: Callable[[str], np.ndarray] | None = None
    source_for: Callable[[str], SourceInfo | None] | None = None
    detection_for: Callable[[], Any] | None = None
    _peek_cache: dict[Path, _SavedPlanePreview] = field(default_factory=dict, repr=False)

    def folder(self, sid: str) -> Path:
        """Return the folder holding this scan's planes."""
        return scan_dir(self.root, sid)

    def reserve_plane_id(self, sid: str, minimum: int) -> int:
        """Reserve the next plane ID on disk before using it in an edit."""
        folder = self.folder(sid)
        return reserve_number(self.root, folder / ".next-plane-id", minimum)

    def load(self, sid: str) -> LoadedScan:
        """Read one scan’s editable plane records and associated point indices."""
        folder = self.folder(sid)
        saved_planes, unreadable = scan_plane_files(folder, editable=True)
        editable_planes = []
        for files in saved_planes:
            document, plane_id = files.doc, files.plane_id
            try:
                indices = load_plane_indices(folder, plane_id, files=files)
                coarse_plane, clicked = document.get("coarse_plane"), document.get("clicked")
                editable_planes.append(
                    PlaneRegion(
                        id=plane_id,
                        name=str(document.get("name") or f"p{plane_id}"),
                        indices=indices,
                        clicked=None if not clicked else np.asarray(clicked, dtype=np.float64),
                        coarse_plane=None if not coarse_plane else np.asarray(coarse_plane, dtype=np.float64),
                        fit=load_plane_fit(folder, plane_id, indices, files=files),
                    )
                )
            except Exception as error:  # reading one plane: any failure makes it unreadable
                unreadable[plane_id] = f"plane_{plane_id:03d}: {type(error).__name__}: {error}"
        warn_unreadable(folder, unreadable)
        return LoadedScan(tuple(editable_planes), unreadable)

    def peek(self, sid: str) -> list[PlaneSummary]:
        """Read plane summaries and reuse them while the directory signature agrees."""
        return list(self._saved_plane_preview(self.folder(sid)).summaries)

    def peek_unreadable(self, sid: str) -> dict[int, str]:
        """List the saved planes that cannot be read, with the reason for each."""
        return dict(self._saved_plane_preview(self.folder(sid)).unreadable)

    def _saved_plane_preview(self, folder: Path) -> _SavedPlanePreview:
        directory = planes_dir(folder)
        signature = _dir_signature(directory)
        cached = self._peek_cache.get(folder)
        if signature is not None and cached is not None and cached.signature == signature:
            return cached
        saved_planes, unreadable = scan_plane_files(folder, editable=True)
        summaries = tuple(PlaneSummary.from_doc(plane.doc) for plane in saved_planes)
        preview = _SavedPlanePreview(signature, summaries, dict(unreadable))
        if signature is not None and signature == _dir_signature(directory):
            self._peek_cache[folder] = preview
        else:
            self._peek_cache.pop(folder, None)
        return preview

    def save(self, sid: str, planes: Sequence[PlaneRegion], *, delete: Iterable[int] = ()) -> None:
        """Publish changed plane records, their point files and requested deletions."""
        folder = self.folder(sid)
        removed_ids = {int(plane_id) for plane_id in delete} - {plane.id for plane in planes}
        if not planes and not removed_ids:
            return
        scan_points = None
        if planes:
            if self.points_for is None:
                raise RuntimeError("DiskPlaneRepository needs points_for to save")
            scan_points = self.points_for(sid)
            for plane in planes:
                try:
                    vertex_row_indices(plane.indices, len(scan_points), label=f"{sid}/{plane.name}")
                except IndexError as error:
                    raise ValueError(str(error)) from error
        detection = self.detection_for() if self.detection_for is not None else None
        # Everything that may fail runs before the swap (reading the source
        # PLY header included); nothing after it can turn a done save into an error.
        source = self.source_for(sid) if self.source_for is not None else None

        def stage_changed_planes(stager) -> None:
            for plane in planes:
                stage_plane(
                    stager.plane(plane.id), plane.id, plane.name,
                    points=scan_points[plane.indices],
                    indices=plane.indices,
                    coarse_plane=plane.coarse_plane,
                    clicked=plane.clicked,
                    detection=detection,
                    fit_summary=None if plane.fit is None else thaw(plane.fit),
                )

        commit_planes(folder, stage_changed_planes, replaced={plane.id for plane in planes} | removed_ids)
        if source is not None and detection is not None:
            try:
                plane_count = len(scan_plane_files(folder)[0])
                save_manifest(folder, source, detection, n_planes=plane_count)
            except Exception as error:  # the planes are saved; the manifest is a summary of them
                log.warning("%s: planes saved, but manifest.json could not be written (%s)", folder, error)
