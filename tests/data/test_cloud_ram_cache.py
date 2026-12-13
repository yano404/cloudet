"""CloudRamCache: entry limit, point budget, path/size/mtime key."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.data.cloud_memory_cache import CloudCacheKey, CloudRamCache, cloud_cache_key


def _slot(n: int, *, key: CloudCacheKey) -> dict:
    return {
        "points": np.zeros((n, 3), dtype=np.float64),
        "display": None,
        "grid": None,
        "path": key.path,
        "n_points": n,
    }


def test_max_entries_one():
    cache = CloudRamCache(max_entries=1, max_points=1_000_000)
    k1 = CloudCacheKey("a.ply", 1, 1)
    k2 = CloudCacheKey("b.ply", 1, 1)
    assert cache.put("s1", _slot(10, key=k1), key=k1)
    assert cache.put("s2", _slot(10, key=k2), key=k2)
    assert cache.take("s1", key=k1) is None
    got = cache.take("s2", key=k2)
    assert got is not None and got["n_points"] == 10


def test_rejects_cloud_over_budget():
    """Point budget rejects oversized cloud."""
    cache = CloudRamCache(max_entries=1, max_points=100)
    k = CloudCacheKey("big.ply", 1, 1)
    assert not cache.put("s1", _slot(101, key=k), key=k)
    assert cache.take("s1", key=k) is None


def test_key_mismatch_misses():
    cache = CloudRamCache(max_entries=1, max_points=1_000_000)
    k = CloudCacheKey("a.ply", 10, 100)
    cache.put("s1", _slot(5, key=k), key=k)
    assert cache.take("s1", key=CloudCacheKey("a.ply", 10, 999)) is None


def test_cloud_cache_key_from_file(tmp_path: Path):
    p = tmp_path / "c.ply"
    p.write_bytes(b"ply\n")
    key = cloud_cache_key(p)
    assert key is not None
    assert key.size == p.stat().st_size
    assert key.path == str(p.resolve())
    assert cloud_cache_key(tmp_path / "missing.ply") is None
