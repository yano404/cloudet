"""RAM cache of recently opened PLY clouds with a point budget.

Scan edit state lives in :mod:`cloudet.mark.plane_model`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cloudet.data.cloud_identity import CloudSource, capture_cloud_source

__all__ = [
    "CloudCacheKey",
    "CloudRamCache",
    "cloud_cache_key",
]


def cloud_cache_key(path: str | Path | CloudSource) -> "CloudCacheKey | None":
    """Use a captured source for RAM storage or capture the file for a lookup."""
    source = capture_cloud_source(path)
    if source.version is None:
        return None
    return CloudCacheKey(str(source.path), source.version.size_bytes, source.version.modified_ns,
                         device=source.version.device, inode=source.version.inode, changed_ns=source.version.changed_ns)


@dataclass(frozen=True)
class CloudCacheKey:
    """The resolved point file and the file state represented by a RAM slot."""

    path: str
    size: int
    mtime_ns: int
    device: int | None = None
    inode: int | None = None
    changed_ns: int | None = None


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

    def set_point_budget(self, points: int) -> None:
        """Discard cached clouds that do not fit the changed point budget."""
        self.max_points = points
        self._evict()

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

    def peek(self, sid: str, *, key: CloudCacheKey | None) -> dict[str, Any] | None:
        """``sid``'s slot without removing it (None if absent or ``key`` differs)."""
        slot = self._slots.get(sid)
        if slot is None or (key is not None and slot.get("key") != key):
            return None
        return slot

    def _evict(self) -> None:
        while len(self._order) > int(self.max_entries):
            old = self._order.pop(0)
            self._slots.pop(old, None)
        while self._order and self.total_points() > int(self.max_points):
            old = self._order.pop(0)
            self._slots.pop(old, None)
