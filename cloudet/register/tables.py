"""Merge and count the observation tests associated with an adjustment."""

from __future__ import annotations

from collections import Counter

from cloudet.data.marker_types import reading_test_key

__all__ = [
    "LEVEL_WORDS",
    "test_counts",
    "with_exact",
]

STICKER = "sticker"
LEVEL_WORDS = {"strong": "strongly suspect", "suspect": "suspect", "ok": "ok"}


def with_exact(doc: dict | None, loo: dict | None, *, include_quick: bool = True) -> dict | None:
    """Attach the Check results, preserving each row's exact or approximate method.

    A check of another adjustment (``loo["stale"]``,
    :func:`cloudet.register.loo.load_leave_one_out` with ``old``) gives its tests marked stale,
    with the adjustment's own quick test kept beside as ``now``."""
    if not doc or not loo:
        return doc
    stale = bool(loo.get("stale"))

    def pick(checked: dict | None, quick: dict | None) -> dict | None:
        if checked is None:
            return quick if include_quick else None
        return {**checked, "stale": True, "now": quick} if stale else checked

    merged = dict(doc)
    photogrammetry = doc.get("photogrammetry")
    if photogrammetry:
        photo_tests = loo.get("photogrammetry", {})
        merged["photogrammetry"] = {
            **photogrammetry,
            "points": [{**point, "test": pick(photo_tests.get(point["name"]), point.get("test"))}
                       for point in photogrammetry.get("points", [])],
        }
    observation_tests = loo.get("observations", {})
    observations = doc.get("observations", [])
    counts = Counter((row["scan"], row["marker"]) for row in observations)
    merged["observations"] = [
        {**row, "test": pick(_check_for_reading(observation_tests, row, counts), row.get("test"))}
        for row in observations
    ]
    overlap_tests = loo.get("edges", {})
    merged["edges"] = [
        {**overlap, "test": pick(overlap_tests.get(f"{overlap['source']}/{overlap['target']}"), overlap.get("test"))}
        if overlap.get("used") else overlap
        for overlap in doc.get("edges", [])
    ]
    return merged


def _check_for_reading(tests, row, counts):
    scan, marker = row["scan"], row["marker"]
    if counts[(scan, marker)] == 1:
        return tests.get(reading_test_key(scan, marker))
    identity = row.get("reading_id")
    return tests.get(reading_test_key(scan, marker, identity)) if identity else None


def test_counts(doc: dict | None) -> dict:
    """``{"photogrammetry"|"cones"|"stickers"|"edges": {"strong": n, "suspect": n, "tested": n}}``."""
    counts = {kind: {"strong": 0, "suspect": 0, "tested": 0}
              for kind in ("photogrammetry", "cones", "stickers", "edges")}
    if not doc:
        return counts
    for point in (doc.get("photogrammetry") or {}).get("points", []):
        _count(counts["photogrammetry"], point.get("test"))
    for observation in doc.get("observations", []):
        kind = "stickers" if observation.get("kind") == STICKER else "cones"
        _count(counts[kind], observation.get("test"))
    for overlap in doc.get("edges", []):
        if overlap.get("used"):
            _count(counts["edges"], overlap.get("test"))
    return counts


def _count(counts: dict, test: dict | None) -> None:
    if test and "p" in test:
        counts["tested"] += 1
        level = test.get("level")
        if level in ("strong", "suspect"):
            counts[level] += 1
