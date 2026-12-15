"""Read and publish the editable planes saved for each scan."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
import numpy as np
from cloudet.core.plyio import vertex_row_indices
from cloudet.data.files import reserve_number
from cloudet.data.mark_planes.files import commit_planes, scan_plane_files, warn_unreadable
from cloudet.data.mark_planes.fits import load_plane_fit
from cloudet.data.mark_planes.storage import load_plane_indices, stage_plane
from cloudet.data.manifest import SourceInfo, save_manifest
from cloudet.data.layout import scan_dir
from cloudet.data.osfiles import glob_files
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


def _dir_signature(directory: Path) -> tuple:
    try:
        return tuple(
            (path.name, path.stat().st_mtime_ns, path.stat().st_size)
            for path in sorted(glob_files(directory, "plane_*"))
        )
    except OSError:
        return ()


@dataclass
class DiskPlaneRepository:
    """Saved Mark planes in each scan directory.

    Each scan keeps its planes under ``<root>/scans/<id>/``.
    Saving needs ``points_for(sid)`` (the scan's source cloud, to write each
    plane's PLY); with ``source_for(sid)`` it also writes ``manifest.json``.

    Which planes are readable, and how each plane is published, is :mod:`cloudet.data.mark_planes.files`. Saving writes only the planes
    it is given; planes that could not be read and files cloudet does not
    own are never touched.
    """

    root: Path
    points_for: Callable[[str], np.ndarray] | None = None
    source_for: Callable[[str], SourceInfo | None] | None = None
    detection_for: Callable[[], Any] | None = None
    _peek_cache: dict = field(default_factory=dict, repr=False)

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
        found, unreadable = scan_plane_files(folder, editable=True)
        loaded = []
        for files in found:
            record, plane_id = files.doc, files.plane_id
            try:
                indices = load_plane_indices(folder, plane_id, files=files)
                coarse, clicked = record.get("coarse_plane"), record.get("clicked")
                loaded.append(
                    PlaneRegion(
                        id=plane_id,
                        name=str(record.get("name") or f"p{plane_id}"),
                        indices=indices,
                        clicked=None if not clicked else np.asarray(clicked, dtype=np.float64),
                        coarse_plane=None if not coarse else np.asarray(coarse, dtype=np.float64),
                        fit=load_plane_fit(folder, plane_id, indices, files=files),
                    )
                )
            except Exception as error:  # reading one plane: any failure makes it unreadable
                unreadable[plane_id] = f"plane_{plane_id:03d}: {type(error).__name__}: {error}"
        warn_unreadable(folder, unreadable)
        return LoadedScan(tuple(loaded), unreadable)

    def peek(self, sid: str) -> list[PlaneSummary]:
        """Read plane summaries and reuse them while the directory signature agrees."""
        folder = self.folder(sid)
        signature = _dir_signature(folder / "planes")
        cached = self._peek_cache.get(folder)
        if cached is not None and cached[0] == signature:
            return list(cached[1])
        found, unreadable = scan_plane_files(folder, editable=True)
        summaries = [PlaneSummary.from_doc(plane.doc) for plane in found]
        self._peek_cache[folder] = (_dir_signature(folder / "planes"), tuple(summaries), dict(unreadable))
        return summaries

    def peek_unreadable(self, sid: str) -> dict[int, str]:
        """The planes of ``sid`` on disk that cannot be read (id -> why), as :meth:`peek` found them."""
        self.peek(sid)
        return dict(self._peek_cache[self.folder(sid)][2])

    def save(self, sid: str, planes: Sequence[PlaneRegion], *, delete: Iterable[int] = ()) -> None:
        """Publish changed plane records, their point files and requested deletions."""
        folder = self.folder(sid)
        delete = {int(i) for i in delete} - {plane.id for plane in planes}
        if not planes and not delete:
            return
        points = None
        if planes:
            if self.points_for is None:
                raise RuntimeError("DiskPlaneRepository needs points_for to save")
            points = self.points_for(sid)
            for plane in planes:
                try:
                    vertex_row_indices(plane.indices, len(points), label=f"{sid}/{plane.name}")
                except IndexError as error:
                    raise ValueError(str(error)) from error
        detection = self.detection_for() if self.detection_for is not None else None
        # Everything that may fail runs before the swap (reading the source
        # PLY header included); nothing after it can turn a done save into an error.
        source = self.source_for(sid) if self.source_for is not None else None

        def stage(stager) -> None:
            for plane in planes:
                stage_plane(
                    stager.plane(plane.id), plane.id, plane.name,
                    points=points[plane.indices],
                    indices=plane.indices,
                    coarse_plane=plane.coarse_plane,
                    clicked=plane.clicked,
                    detection=detection,
                    fit_summary=None if plane.fit is None else thaw(plane.fit),
                )

        commit_planes(folder, stage, replaced={plane.id for plane in planes} | delete)
        if source is not None and detection is not None:
            try:
                plane_count = len(scan_plane_files(folder)[0])
                save_manifest(folder, source, detection, n_planes=plane_count)
            except Exception as error:  # the planes are saved; the manifest is a summary of them
                log.warning("%s: planes saved, but manifest.json could not be written (%s)", folder, error)
