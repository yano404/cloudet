"""PlaneRegion repository."""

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
    def load(self, sid: str) -> LoadedScan: ...

    def peek(self, sid: str) -> list[PlaneSummary]: ...

    def save(self, sid: str, planes: Sequence[PlaneRegion], *, delete: Iterable[int] = ()) -> None:
        """Write ``planes`` (new or changed) and remove the planes ``delete``; leave every other plane alone."""


def _dir_signature(directory: Path) -> tuple:
    try:
        return tuple(
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(glob_files(directory, "plane_*"))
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
        folder = self.folder(sid)
        return reserve_number(self.root, folder / ".next-plane-id", minimum)

    def load(self, sid: str) -> LoadedScan:
        d = self.folder(sid)
        found, bad = scan_plane_files(d, editable=True)
        out = []
        for files in found:
            doc, gid = files.doc, files.plane_id
            try:
                indices = load_plane_indices(d, gid, files=files)
                coarse, clicked = doc.get("coarse_plane"), doc.get("clicked")
                out.append(
                    PlaneRegion(
                        id=gid,
                        name=str(doc.get("name") or f"p{gid}"),
                        indices=indices,
                        clicked=None if not clicked else np.asarray(clicked, dtype=np.float64),
                        coarse_plane=None if not coarse else np.asarray(coarse, dtype=np.float64),
                        fit=load_plane_fit(d, gid, indices, files=files),
                    )
                )
            except Exception as e:  # reading one plane: any failure makes it unreadable
                bad[gid] = f"plane_{gid:03d}: {type(e).__name__}: {e}"
        warn_unreadable(d, bad)
        return LoadedScan(tuple(out), bad)

    def peek(self, sid: str) -> list[PlaneSummary]:
        d = self.folder(sid)
        sig = _dir_signature(d / "planes")
        hit = self._peek_cache.get(d)
        if hit is not None and hit[0] == sig:
            return list(hit[1])
        found, bad = scan_plane_files(d, editable=True)
        out = [PlaneSummary.from_doc(g.doc) for g in found]
        self._peek_cache[d] = (_dir_signature(d / "planes"), tuple(out), dict(bad))
        return out

    def peek_unreadable(self, sid: str) -> dict[int, str]:
        """The planes of ``sid`` on disk that cannot be read (id -> why), as :meth:`peek` found them."""
        self.peek(sid)
        return dict(self._peek_cache[self.folder(sid)][2])

    def save(self, sid: str, planes: Sequence[PlaneRegion], *, delete: Iterable[int] = ()) -> None:
        d = self.folder(sid)
        delete = {int(i) for i in delete} - {g.id for g in planes}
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
            for g in planes:
                stage_plane(
                    stager.plane(g.id), g.id, g.name,
                    points=points[g.indices],
                    indices=g.indices,
                    coarse_plane=g.coarse_plane,
                    clicked=g.clicked,
                    detection=detection,
                    fit_summary=None if g.fit is None else thaw(g.fit),
                )

        commit_planes(d, stage, replaced={g.id for g in planes} | delete)
        if source is not None and detection is not None:
            try:
                n = len(scan_plane_files(d)[0])
                save_manifest(d, source, detection, n_planes=n)
            except Exception as e:  # the planes are saved; the manifest is a summary of them
                log.warning("%s: planes saved, but manifest.json could not be written (%s)", d, e)
