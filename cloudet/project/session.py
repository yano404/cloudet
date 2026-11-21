"""Per-scan in-memory edit state for multi-scan projects (Qt-free).

Distinguishes **unread** (no entry) from **empty** (entry with ``groups=[]``).
Only explicit mutators change state; dirty / count queries never write.

Also provides :class:`CloudRamCache` for recently opened PLY clouds (path /
size / mtime keyed, point-budget capped).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from cloudet.registration.multiscan import (
    PHASE_REGISTER,
    groups_fingerprint,
)

__all__ = [
    "CloudCacheKey",
    "CloudRamCache",
    "ScanEditState",
    "ScanSessionStore",
    "cloud_cache_key",
]


def cloud_cache_key(path: str | Path) -> "CloudCacheKey | None":
    """Identity of a PLY file for RAM cache lookup (path, size, mtime)."""
    p = Path(path)
    try:
        st = p.stat()
        resolved = str(p.resolve())
    except OSError:
        return None
    return CloudCacheKey(
        path=resolved,
        size=int(st.st_size),
        mtime_ns=int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))),
    )


@dataclass(frozen=True)
class CloudCacheKey:
    path: str
    size: int
    mtime_ns: int


@dataclass
class CloudRamCache:
    """Small LRU of decoded clouds (not including the currently open scan).

    ``max_entries`` defaults to 1 (open + one cached ⇒ at most two in RAM).
    ``max_points`` caps the sum of point counts across cached slots.
    """

    max_entries: int = 1
    max_points: int = 20_000_000
    _order: list[str] = field(default_factory=list)
    _slots: dict[str, dict[str, Any]] = field(default_factory=dict)

    def clear(self) -> None:
        self._order.clear()
        self._slots.clear()

    def total_points(self) -> int:
        return sum(int(s.get("n_points", 0)) for s in self._slots.values())

    def put(self, sid: str, slot: dict[str, Any], *, key: CloudCacheKey) -> bool:
        """Store ``slot`` under ``sid``. Returns False if rejected by budget."""
        n = int(slot.get("n_points") or len(slot.get("points", ())))
        if n <= 0:
            return False
        # Alone must fit; otherwise never cache this cloud.
        if n > int(self.max_points):
            return False
        payload = dict(slot)
        payload["n_points"] = n
        payload["key"] = key
        self._slots[sid] = payload
        if sid in self._order:
            self._order.remove(sid)
        self._order.append(sid)
        self._evict()
        return sid in self._slots

    def take(self, sid: str, *, key: CloudCacheKey | None) -> dict[str, Any] | None:
        """Pop ``sid`` if present and ``key`` matches (or key is None)."""
        slot = self._slots.pop(sid, None)
        if sid in self._order:
            self._order.remove(sid)
        if slot is None:
            return None
        if key is not None and slot.get("key") != key:
            return None
        return slot

    def _evict(self) -> None:
        while len(self._order) > int(self.max_entries):
            old = self._order.pop(0)
            self._slots.pop(old, None)
        while self._order and self.total_points() > int(self.max_points):
            old = self._order.pop(0)
            self._slots.pop(old, None)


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
