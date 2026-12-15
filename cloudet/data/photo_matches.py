"""Store the correspondence between photogrammetry points and stickers."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cloudet.core.se3 import transform_similarity_rows
from cloudet.data.constants import PHOTO_SAME_POINT_MM
from cloudet.data.files import json_digest, project_writer
from cloudet.data.formats import MATCHES, load_payload, store_payload
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet


@dataclass(frozen=True)
class Similarity:
    """``x_common = scale * rotation @ x_photo + translation``."""

    rotation: np.ndarray
    translation: np.ndarray
    scale: float = 1.0

    def apply(self, x) -> np.ndarray:
        """Transform photogrammetry coordinates into the common frame."""
        return transform_similarity_rows(self, x)

    def inverse(self) -> "Similarity":
        """Return the transformation back into the photogrammetry frame."""
        inverse_rotation = self.rotation.T
        return Similarity(inverse_rotation, -(inverse_rotation @ self.translation) / self.scale, 1.0 / self.scale)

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
        """Describe whether a pair is excluded, fixed by hand, or automatic."""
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
    original_pair_version: str | None = None

    def __post_init__(self) -> None:
        """One point, one sticker: a result that breaks it is never made (nor written)."""
        seen_points: set[str] = set()
        seen_stickers: set[str] = set()
        for pair in self.used_pairs():
            if pair.photo in seen_points:
                raise ValueError(f"point {pair.photo} is paired twice")
            if pair.marker in seen_stickers:
                raise ValueError(f"sticker {pair.marker} is paired twice")
            seen_points.add(pair.photo)
            seen_stickers.add(pair.marker)

    def used_pairs(self) -> list[MatchPair]:
        """Return paired measurements that are in use."""
        return [pair for pair in self.pairs if not pair.excluded]

    @property
    def rms_mm(self) -> float:
        """Return the root mean square of the available pair distances."""
        distances = [pair.distance_mm for pair in self.used_pairs() if pair.distance_mm is not None]
        return float(np.sqrt(np.mean(np.square(distances)))) if distances else float("nan")

    @property
    def max_mm(self) -> float:
        """Return the largest available pair distance."""
        distances = [pair.distance_mm for pair in self.used_pairs() if pair.distance_mm is not None]
        return float(max(distances)) if distances else float("nan")


def photo_coordinate_tuple(coordinates) -> tuple[float, float, float]:
    """Convert a photogrammetry point to coordinates for the record."""
    return tuple(float(value) for value in coordinates)


def matches_path(root: str | Path) -> Path:
    """``<root>/registration/photogrammetry_matches.json``."""
    return Path(root) / "registration" / MATCHES_FILE


def save_matches(root: str | Path, res: MatchResult, *, inputs=()) -> Path:
    """Publish the matching record while retaining its original pair version."""
    path = matches_path(root)
    with project_writer(root):
        document = match_document(res)
        try:
            original_version = load_payload(path, MATCHES).get("original_pair_version")
        except FileNotFoundError:
            original_version = None
        if original_version is not None:
            document["original_pair_version"] = original_version
        return store_payload(path, MATCHES, document, root=root, inputs=inputs)


def match_document(res: MatchResult) -> dict:
    """Encode the pairs and their fitted placement using the saved record fields."""
    similarity = res.similarity
    return {
        "version": MATCHES_VERSION,
        "units": "mm",
        "tolerance_mm": float(res.tolerance_mm),
        "fixed_scale": bool(res.fixed_scale),
        "similarity": {"rotation": [[float(value) for value in row] for row in similarity.rotation],
                       "translation": [float(value) for value in similarity.translation],
                       "scale": float(similarity.scale)},
        "matches": {"best": int(res.best_matches), "second": int(res.second_matches),
                    "rms_mm": None if not np.isfinite(res.rms_mm) else round(res.rms_mm, 6),
                    "max_mm": None if not np.isfinite(res.max_mm) else round(res.max_mm, 6)},
        "pairs": [{"photo": pair.photo, "marker": pair.marker,
                   **({"photo_xyz": list(pair.photo_xyz)} if pair.photo_xyz is not None else {}),
                   **({"distance_mm": float(pair.distance_mm)} if pair.distance_mm is not None else {}),
                   **({"fixed": True} if pair.fixed else {}), **({"excluded": True} if pair.excluded else {}),
                   **({"note": pair.note} if pair.note else {})}
                  for pair in res.pairs],
        "unmatched_photo": list(res.unmatched_photo),
        "unmatched_markers": list(res.unmatched_markers),
        "warnings": list(res.warnings),
        **({"edits": [dict(edit) for edit in res.edits]} if res.edits else {}),
    }


def matching_state_version(matches: MatchResult | None) -> str | None:
    """Identify the matching values independently of edit timestamps and messages."""
    if matches is None:
        return None
    values = match_document(matches)
    values.pop("edits", None)
    return json_digest(values)


def load_matches(root: str | Path) -> MatchResult | None:
    """Read ``registration/photogrammetry_matches.json``; ``None`` if absent."""
    path = matches_path(root)
    try:
        document = load_payload(path, MATCHES)
    except FileNotFoundError:
        return None
    try:
        return matches_from_document(document)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from None


def matches_from_document(doc):
    """Decode the matching and its placement from saved fields."""
    if int(doc.get("version", 1)) > MATCHES_VERSION:
        raise ValueError(f"unsupported version {doc.get('version')}")
    placement = doc["similarity"]
    similarity = Similarity(np.asarray(placement["rotation"], dtype=np.float64),
                            np.asarray(placement["translation"], dtype=np.float64),
                            float(placement.get("scale", 1.0)))
    pairs = [MatchPair(str(row["photo"]), str(row["marker"]),
                       None if row.get("photo_xyz") is None else photo_coordinate_tuple(row["photo_xyz"]),
                       row.get("distance_mm"), fixed=bool(row.get("fixed", False)),
                       excluded=bool(row.get("excluded", False)), note=str(row.get("note", "")))
             for row in doc.get("pairs", [])]
    counts = doc.get("matches", {})
    return MatchResult(
        similarity=similarity, pairs=pairs, tolerance_mm=float(doc.get("tolerance_mm", 2.0)),
        fixed_scale=bool(doc.get("fixed_scale", False)),
        unmatched_photo=list(doc.get("unmatched_photo", [])), unmatched_markers=list(doc.get("unmatched_markers", [])),
        warnings=list(doc.get("warnings", [])), best_matches=int(counts.get("best", 0)), second_matches=int(counts.get("second", 0)),
        edits=[dict(edit) for edit in doc.get("edits") or []],
        original_pair_version=doc.get("original_pair_version"),
    )


def pair_input_problem(pair, point, usable_stickers) -> str | None:
    """Explain why the saved link no longer identifies a usable measurement."""
    if point is None:
        return f"point {pair.photo} is not in photogrammetry.json"
    if not point.use:
        return f"point {pair.photo} is not used"
    if pair.photo_xyz is not None and np.max(np.abs(np.asarray(point.xyz) - pair.photo_xyz)) > PHOTO_SAME_POINT_MM:
        return f"point {pair.photo} is not the point it was matched for"
    if pair.marker not in usable_stickers:
        return f"sticker {pair.marker} is not a used sticker of markers.json"
    return None


def checked_pairs(points: PhotoSet, matches: MatchResult, markers) -> list[tuple[PhotoPoint, str, str]]:
    """Resolve used pairs to current measurements; refuse a pair whose inputs changed."""
    rows, problems = [], []
    for pair, point, problem in _resolved_pairs(points, matches, markers):
        if problem is None:
            rows.append((point, pair.marker, pair.photo))
        else:
            problems.append(f"{pair.photo}–{pair.marker}: {problem}")
    if problems:
        raise ValueError(
            f"the photogrammetry matches no longer fit the points or the stickers ({len(problems)} pair(s): "
            + "; ".join(problems[:5]) + (" …" if len(problems) > 5 else "")
            + "). Match again."
        )
    return rows


def current_matches(matches, points, markers):
    """Provide only verified pairs for automatic links while leaving the saved choices in place."""
    if matches is None:
        return None
    return replace(matches, pairs=[pair for pair, _, problem in _resolved_pairs(points, matches, markers)
                                   if problem is None])


def _resolved_pairs(points, matches, markers):
    stickers = set() if markers is None else {row.marker for row in markers.used() if row.kind == "sticker"}
    by_name = {} if points is None else {point.name: point for point in points.points}
    for pair in matches.used_pairs():
        point = by_name.get(pair.photo)
        yield pair, point, pair_input_problem(pair, point, stickers)
