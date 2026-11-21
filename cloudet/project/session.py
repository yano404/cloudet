"""Per-scan in-memory edit state for multi-scan projects (Qt-free).

Distinguishes **unread** (no entry) from **empty** (entry with ``groups=[]``).
Only explicit mutators change state; dirty / count queries never write.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Sequence

from cloudet.registration.multiscan import (
    PHASE_REGISTER,
    groups_fingerprint,
)

__all__ = ["ScanEditState", "ScanSessionStore"]


@dataclass
class ScanEditState:
    """Groups for one (phase, scan), plus the disk fingerprint at last load/save."""

    groups: list[dict]
    disk_fp: str


@dataclass
class ScanSessionStore:
    """Edit buffer keyed by ``(phase, scan_id)``.

    Mutators: :meth:`put`, :meth:`mark_saved`, :meth:`discard`,
    :meth:`discard_dirty`, :meth:`set_phase`, :meth:`clear`.
    Queries (:meth:`has`, :meth:`get`, :meth:`is_dirty`, :meth:`dirty_sids`)
    never modify the store.
    """

    phase: str = PHASE_REGISTER
    _by_key: dict[tuple[str, str], ScanEditState] = field(default_factory=dict)

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def clear(self) -> None:
        self._by_key.clear()

    def _key(self, sid: str, phase: str | None = None) -> tuple[str, str]:
        return (self.phase if phase is None else phase, sid)

    def has(self, sid: str, *, phase: str | None = None) -> bool:
        return self._key(sid, phase) in self._by_key

    def get(self, sid: str, *, phase: str | None = None) -> ScanEditState | None:
        entry = self._by_key.get(self._key(sid, phase))
        if entry is None:
            return None
        return ScanEditState(
            groups=copy.deepcopy(entry.groups),
            disk_fp=entry.disk_fp,
        )

    def put(
        self,
        sid: str,
        groups: Sequence[dict],
        *,
        disk_fp: str,
        phase: str | None = None,
    ) -> None:
        self._by_key[self._key(sid, phase)] = ScanEditState(
            groups=copy.deepcopy(list(groups)),
            disk_fp=str(disk_fp),
        )

    def mark_saved(
        self,
        sid: str,
        groups: Sequence[dict],
        *,
        phase: str | None = None,
    ) -> None:
        """Record groups as matching disk (``disk_fp`` = fingerprint of ``groups``)."""
        fp = groups_fingerprint(groups)
        self.put(sid, groups, disk_fp=fp, phase=phase)

    def discard(self, sid: str, *, phase: str | None = None) -> None:
        self._by_key.pop(self._key(sid, phase), None)

    def discard_dirty(self, *, phase: str | None = None) -> list[str]:
        """Drop dirty entries in ``phase``; return discarded scan ids."""
        ph = self.phase if phase is None else phase
        dropped: list[str] = []
        for sid in list(self.dirty_sids(phase=ph)):
            self.discard(sid, phase=ph)
            dropped.append(sid)
        return dropped

    def is_dirty(
        self,
        sid: str,
        *,
        phase: str | None = None,
        live_groups: Sequence[dict] | None = None,
        live_disk_fp: str | None = None,
    ) -> bool:
        """Whether groups differ from the last known disk fingerprint.

        When ``live_groups`` / ``live_disk_fp`` are given (open scan), those
        values are used and the store is not read for content — and never written.
        """
        if live_groups is not None:
            if live_disk_fp is None:
                return bool(live_groups)
            return groups_fingerprint(live_groups) != live_disk_fp
        entry = self._by_key.get(self._key(sid, phase))
        if entry is None:
            return False
        return groups_fingerprint(entry.groups) != entry.disk_fp

    def dirty_sids(
        self,
        *,
        phase: str | None = None,
        live_sid: str | None = None,
        live_groups: Sequence[dict] | None = None,
        live_disk_fp: str | None = None,
    ) -> list[str]:
        """Scan ids in ``phase`` whose edits differ from disk. Never mutates."""
        ph = self.phase if phase is None else phase
        ids: list[str] = []
        seen: set[str] = set()
        for (p, sid), _entry in self._by_key.items():
            if p != ph or sid in seen:
                continue
            seen.add(sid)
            if live_sid is not None and sid == live_sid and live_groups is not None:
                dirty = self.is_dirty(
                    sid,
                    phase=ph,
                    live_groups=live_groups,
                    live_disk_fp=live_disk_fp,
                )
            else:
                dirty = self.is_dirty(sid, phase=ph)
            if dirty:
                ids.append(sid)
        if (
            live_sid is not None
            and live_groups is not None
            and live_sid not in seen
            and self.is_dirty(
                live_sid,
                phase=ph,
                live_groups=live_groups,
                live_disk_fp=live_disk_fp,
            )
        ):
            ids.append(live_sid)
        return ids
