"""Store the correspondence between photogrammetry points and stickers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.core.se3 import transform_similarity_rows
from cloudet.data.constants import PHOTO_SAME_POINT_MM
from cloudet.data.formats import MATCHES, load_payload, store_payload
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet


@dataclass(frozen=True)
class Similarity:
    """``x_common = scale * rotation @ x_photo + translation``."""

    rotation: np.ndarray
    translation: np.ndarray
    scale: float = 1.0

    def apply(self, x) -> np.ndarray:
        return transform_similarity_rows(self, x)

    def inverse(self) -> "Similarity":
        Rt = self.rotation.T
        return Similarity(Rt, -(Rt @ self.translation) / self.scale, 1.0 / self.scale)

    def __eq__(self, other) -> bool:  # arrays: compare by value
        return (isinstance(other, Similarity) and np.array_equal(self.rotation, other.rotation)
                and np.array_equal(self.translation, other.translation) and self.scale == other.scale)


MATCHES_VERSION = 1


MATCHES_FILE = "photogrammetry_matches.json"


@dataclass(frozen=True)
class MatchPair:
    """Photogrammetry point ``photo`` (at ``photo_xyz`` when matched: a pair
    is for that point, not for whatever later carries its name) is LLP
    sticker ``marker``. ``fixed``: given by hand, kept by every matching;
    ``excluded``: not used (its point and sticker stay unmatched); both
    independent, so a fixed pair excluded and used again is still fixed.
    ``note``: why it was fixed or excluded by hand; kept by every matching."""

    photo: str
    marker: str
    photo_xyz: tuple[float, float, float] | None = None
    distance_mm: float | None = None
    fixed: bool = False
    excluded: bool = False
    note: str = ""

    @property
    def state(self) -> str:
        return "excluded" if self.excluded else "fixed" if self.fixed else "auto"


@dataclass
class MatchResult:
    """Which photogrammetry point is which sticker, and the similarity
    (photogrammetry frame → common frame) of the used pairs."""

    similarity: Similarity
    pairs: list[MatchPair]
    tolerance_mm: float
    fixed_scale: bool = False
    unmatched_photo: list[str] = field(default_factory=list)
    unmatched_markers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    best_matches: int = 0
    second_matches: int = 0
    # every change made by hand, appended, never rewritten ({"at", "op", "photo", "marker", "before", "reason"});
    # every matching carries it over (a pair's note says only why it is as it is now)
    edits: list = field(default_factory=list)

    def __post_init__(self) -> None:
        """One point, one sticker: a result that breaks it is never made (nor written)."""
        seen_p: set[str] = set()
        seen_m: set[str] = set()
        for p in self.used_pairs():
            if p.photo in seen_p:
                raise ValueError(f"point {p.photo} is paired twice")
            if p.marker in seen_m:
                raise ValueError(f"sticker {p.marker} is paired twice")
            seen_p.add(p.photo)
            seen_m.add(p.marker)

    def used_pairs(self) -> list[MatchPair]:
        return [p for p in self.pairs if not p.excluded]

    @property
    def rms_mm(self) -> float:
        d = [p.distance_mm for p in self.used_pairs() if p.distance_mm is not None]
        return float(np.sqrt(np.mean(np.square(d)))) if d else float("nan")

    @property
    def max_mm(self) -> float:
        d = [p.distance_mm for p in self.used_pairs() if p.distance_mm is not None]
        return float(max(d)) if d else float("nan")


def photo_coordinate_tuple(coordinates) -> tuple[float, float, float]:
    """Convert a photogrammetry point to coordinates for the record."""
    return tuple(float(value) for value in coordinates)


def matches_path(root: str | Path) -> Path:
    """``<root>/registration/photogrammetry_matches.json``."""
    return Path(root) / "registration" / MATCHES_FILE


def save_matches(root: str | Path, res: MatchResult, *, inputs=()) -> Path:
    """Write ``registration/photogrammetry_matches.json`` (atomic). Edit a
    pair's ``state`` by hand (``fixed`` / ``excluded``); matching again keeps it."""
    S = res.similarity
    doc = {
        "version": MATCHES_VERSION,
        "units": "mm",
        "tolerance_mm": float(res.tolerance_mm),
        "fixed_scale": bool(res.fixed_scale),
        "similarity": {"rotation": [[float(v) for v in row] for row in S.rotation],
                       "translation": [float(v) for v in S.translation], "scale": float(S.scale)},
        "matches": {"best": int(res.best_matches), "second": int(res.second_matches),
                    "rms_mm": None if not np.isfinite(res.rms_mm) else round(res.rms_mm, 6),
                    "max_mm": None if not np.isfinite(res.max_mm) else round(res.max_mm, 6)},
        "pairs": [{"photo": p.photo, "marker": p.marker,
                   **({"photo_xyz": list(p.photo_xyz)} if p.photo_xyz is not None else {}),
                   **({"distance_mm": p.distance_mm} if p.distance_mm is not None else {}),
                   **({"fixed": True} if p.fixed else {}), **({"excluded": True} if p.excluded else {}),
                   **({"note": p.note} if p.note else {})}
                  for p in res.pairs],
        "unmatched_photo": list(res.unmatched_photo),
        "unmatched_markers": list(res.unmatched_markers),
        "warnings": list(res.warnings),
        **({"edits": [dict(e) for e in res.edits]} if res.edits else {}),
    }
    return store_payload(matches_path(root), MATCHES, doc, root=root, inputs=inputs)


def load_matches(root: str | Path) -> MatchResult | None:
    """Read ``registration/photogrammetry_matches.json``; ``None`` if absent."""
    path = matches_path(root)
    try:
        doc = load_payload(path, MATCHES)
    except FileNotFoundError:
        return None
    try:
        if int(doc.get("version", 1)) > MATCHES_VERSION:
            raise ValueError(f"unsupported version {doc.get('version')}")
        sim = doc["similarity"]
        S = Similarity(np.asarray(sim["rotation"], dtype=np.float64), np.asarray(sim["translation"], dtype=np.float64),
                       float(sim.get("scale", 1.0)))
        pairs = [MatchPair(str(d["photo"]), str(d["marker"]),
                           None if d.get("photo_xyz") is None else photo_coordinate_tuple(d["photo_xyz"]), d.get("distance_mm"),
                           fixed=bool(d.get("fixed", False)), excluded=bool(d.get("excluded", False)),
                           note=str(d.get("note", "")))
                 for d in doc.get("pairs", [])]
        m = doc.get("matches", {})
        return MatchResult(
            similarity=S, pairs=pairs, tolerance_mm=float(doc.get("tolerance_mm", 2.0)),
            fixed_scale=bool(doc.get("fixed_scale", False)),
            unmatched_photo=list(doc.get("unmatched_photo", [])), unmatched_markers=list(doc.get("unmatched_markers", [])),
            warnings=list(doc.get("warnings", [])), best_matches=int(m.get("best", 0)), second_matches=int(m.get("second", 0)),
            edits=[dict(e) for e in doc.get("edits") or []],
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from None


def checked_pairs(points: PhotoSet, matches: MatchResult, markers) -> list[tuple[PhotoPoint, str, str]]:
    """``(point, sticker, point name)`` of every used pair, checked against
    the points and stickers as they are now. A pair whose point is gone, not
    used or not where it was matched (re-imported, renumbered), or whose
    sticker is no longer a used sticker, raises ValueError (Match again):
    every reader of the matches goes through this, so none uses pairs that
    now mean other points."""
    stickers = set() if markers is None else {o.marker for o in markers.used() if o.kind == "sticker"}
    rows, problems = [], []
    for p in matches.used_pairs():
        pt = points.get(p.photo)
        if pt is None:
            problems.append(f"{p.photo}–{p.marker}: point {p.photo} is not in photogrammetry.json")
        elif not pt.use:
            problems.append(f"{p.photo}–{p.marker}: point {p.photo} is not used")
        elif p.photo_xyz is not None and np.max(np.abs(np.asarray(pt.xyz) - p.photo_xyz)) > PHOTO_SAME_POINT_MM:
            problems.append(f"{p.photo}–{p.marker}: point {p.photo} is not the point it was matched for")
        elif p.marker not in stickers:
            problems.append(f"{p.photo}–{p.marker}: sticker {p.marker} is not a used sticker of markers.json")
        else:
            rows.append((pt, p.marker, p.photo))
    if problems:
        raise ValueError(
            f"the photogrammetry matches no longer fit the points or the stickers ({len(problems)} pair(s): "
            + "; ".join(problems[:5]) + (" …" if len(problems) > 5 else "")
            + "). Match again (or exclude those pairs, or turn Use photogrammetry off)"
        )
    return rows
