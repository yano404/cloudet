"""Group repository."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
import numpy as np
from cloudet.data.files import reserve_number
from cloudet.data.group_files import commit_groups, scan_group_files, warn_unreadable
from cloudet.data.store import (
    SourceInfo,
    load_group_fit,
    load_group_indices,
    save_manifest,
    stage_group,
)
from cloudet.data.layout import phase_dir
from cloudet.data.osfiles import glob_files
from cloudet.mark.group_state import (Group, GroupSummary, LoadedScan, log, thaw)


class GroupRepository(Protocol):
    def load(self, phase: str, sid: str) -> LoadedScan: ...

    def peek(self, phase: str, sid: str) -> list[GroupSummary]: ...

    def save(self, phase: str, sid: str, groups: Sequence[Group], *, delete: Iterable[int] = ()) -> None:
        """Write ``groups`` (new or changed) and remove the groups ``delete``; leave every other group alone."""


def _dir_signature(groups_dir: Path) -> tuple:
    try:
        return tuple(
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(glob_files(groups_dir, "group_*"))
        )
    except OSError:
        return ()


@dataclass
class DiskGroupRepository:
    """Groups in project folders on disk.

    ``dir_for(phase, sid)`` is the folder holding ``groups/`` (default:
    ``<root>/scans/<id>/`` for Register, ``<root>/measure/<id>/`` for Measure).
    Saving needs ``points_for(sid)`` (the scan's source cloud, to write each
    group's PLY); with ``source_for(sid)`` it also writes ``manifest.json``.

    Which groups are readable, and how a save replaces ``groups/`` all at
    once, is :mod:`cloudet.data.group_files`. Saving writes only the groups
    it is given; groups that could not be read and files cloudet does not
    own are never touched.
    """

    root: Path | None = None
    points_for: Callable[[str], np.ndarray] | None = None
    source_for: Callable[[str], SourceInfo | None] | None = None
    detection_for: Callable[[], Any] | None = None
    dir_for: Callable[[str, str], Path] | None = None
    _peek_cache: dict = field(default_factory=dict, repr=False)

    def folder(self, phase: str, sid: str) -> Path:
        if self.dir_for is not None:
            return Path(self.dir_for(phase, sid))
        if self.root is None:
            raise ValueError("DiskGroupRepository needs root or dir_for")
        return phase_dir(self.root, sid, phase)

    def reserve_group_id(self, phase: str, sid: str, minimum: int) -> int:
        folder = self.folder(phase, sid)
        project = self.root if self.root is not None else folder
        return reserve_number(project, folder / ".next-group-id", minimum)

    def load(self, phase: str, sid: str) -> LoadedScan:
        d = self.folder(phase, sid)
        found, bad = scan_group_files(d, editable=True)
        out = []
        for files in found:
            doc, gid = files.doc, files.gid
            try:
                indices = load_group_indices(d, gid, files=files)
                coarse, clicked = doc.get("coarse_plane"), doc.get("clicked")
                out.append(
                    Group(
                        id=gid,
                        name=str(doc.get("name") or f"G{gid}"),
                        indices=indices,
                        clicked=None if not clicked else np.asarray(clicked, dtype=np.float64),
                        coarse_plane=None if not coarse else np.asarray(coarse, dtype=np.float64),
                        fit=load_group_fit(d, gid, indices, files=files),
                    )
                )
            except Exception as e:  # reading one group: any failure makes it unreadable
                bad[gid] = f"group_{gid:03d}: {type(e).__name__}: {e}"
        warn_unreadable(d, bad)
        return LoadedScan(tuple(out), bad)

    def peek(self, phase: str, sid: str) -> list[GroupSummary]:
        d = self.folder(phase, sid)
        sig = _dir_signature(d / "groups")
        hit = self._peek_cache.get(d)
        if hit is not None and hit[0] == sig:
            return list(hit[1])
        found, bad = scan_group_files(d, editable=True)
        out = [GroupSummary.from_doc(g.doc) for g in found]
        self._peek_cache[d] = (_dir_signature(d / "groups"), tuple(out), dict(bad))
        return out

    def peek_unreadable(self, phase: str, sid: str) -> dict[int, str]:
        """The groups of ``sid`` on disk that cannot be read (id -> why), as :meth:`peek` found them."""
        self.peek(phase, sid)
        return dict(self._peek_cache[self.folder(phase, sid)][2])

    def save(self, phase: str, sid: str, groups: Sequence[Group], *, delete: Iterable[int] = ()) -> None:
        d = self.folder(phase, sid)
        delete = {int(i) for i in delete} - {g.id for g in groups}
        if not groups and not delete:
            return
        points = None
        if groups:
            if self.points_for is None:
                raise RuntimeError("DiskGroupRepository needs points_for to save")
            points = self.points_for(sid)
            for g in groups:
                if len(g.indices) and int(g.indices.max()) >= len(points):
                    raise ValueError(f"{sid}/{g.name}: indices exceed the cloud ({len(points):,} points)")
        detection = self.detection_for() if self.detection_for is not None else None
        # Everything that may fail runs before the swap (reading the source
        # PLY header included); nothing after it can turn a done save into an error.
        source = self.source_for(sid) if self.source_for is not None else None

        def stage(stager) -> None:
            for g in groups:
                stage_group(
                    stager.group(g.id), g.id, g.name,
                    points=points[g.indices],
                    indices=g.indices,
                    coarse_plane=g.coarse_plane,
                    clicked=g.clicked,
                    detection=detection,
                    fit_summary=None if g.fit is None else thaw(g.fit),
                )

        commit_groups(d, stage, replaced={g.id for g in groups} | delete)
        if source is not None and detection is not None:
            try:
                n = len(scan_group_files(d)[0])
                save_manifest(d, source, detection, n_groups=n)
            except Exception as e:  # the groups are saved; the manifest is a summary of them
                log.warning("%s: groups saved, but manifest.json could not be written (%s)", d, e)
