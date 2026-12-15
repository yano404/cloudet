"""Match photogrammetry points to the sticker centres in a registered scan set."""

from __future__ import annotations

from pathlib import Path

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from cloudet.data.markers import load_markers
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.registration_files import load_transforms
from cloudet.register.constants import (
    LLP_POINT_SIGMA_MM,
    SYMMETRY_SHARE,
)
from cloudet.core.se3 import transform_point
from cloudet.data.files import capture_reads, project_writer, read_bytes
from cloudet.data.constants import PHOTO_SAME_POINT_MM
from cloudet.data.photo_matches import (
    MatchPair,
    MatchResult,
    Similarity,
    photo_coordinate_tuple,
    checked_pairs,
    load_matches,
    matches_path,
    matching_state_version,
    save_matches,
)
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry
from cloudet.data.records import edit_timestamp, record_inputs
from cloudet.register.photo_similarity import PhotoMatchOptions, fit_similarity, similarity_hypotheses

__all__ = [
    "checked_pairs",
    "LLP_POINT_SIGMA_MM",
    "MatchPair",
    "MatchResult",
    "PhotoMatchOptions",
    "PhotoPoint",
    "PhotoSet",
    "Similarity",
    "fit_similarity",
    "llp_sticker_points",
    "load_matches",
    "load_photogrammetry",
    "match_auto",
    "match_from_pairs",
    "match_project",
    "save_matches",
]


def llp_sticker_points(markers, transforms: dict) -> dict[str, np.ndarray]:
    """``{sticker name: xyz}`` in the common frame: each used sticker
    observation moved by its scan's transform (``x_common = T @ x``), the
    observations of one sticker averaged. Scans without a transform are left out."""
    acc: dict[str, list[np.ndarray]] = {}
    for o in markers.observations:
        if o.kind != "sticker" or not o.use or o.scan not in transforms:
            continue
        T = np.asarray(transforms[o.scan], dtype=np.float64)
        acc.setdefault(o.marker, []).append(transform_point(T, np.asarray(o.xyz, dtype=np.float64)))
    return {m: np.mean(v, axis=0) for m, v in acc.items()}


_NEAR_LIMIT_FRACTION = 0.7  # Flag pairs approaching or just beyond the matching tolerance.
_REFINEMENT_ROUNDS = 10  # Maximum alternations of assignment and similarity fitting.


@dataclass(frozen=True)
class _PairingData:
    """Keep the same point indices through matching and result construction."""

    sticker_names: tuple[str, ...]
    photo_names: tuple[str, ...]
    stickers: np.ndarray
    photos: np.ndarray
    fixed: tuple[tuple[int, int], ...]
    retained: tuple[MatchPair, ...]
    free_stickers: set[int]
    free_photos: set[int]

    @classmethod
    def index_readings(cls, stickers, photos, fixed, retained):
        """Index the names without changing their input order."""
        sticker_names, photo_names = tuple(stickers), tuple(photos)
        sticker_indices = {name: index for index, name in enumerate(sticker_names)}
        photo_indices = {name: index for index, name in enumerate(photo_names)}
        fixed_indices = tuple((sticker_indices[sticker], photo_indices[point]) for sticker, point in fixed)
        held_stickers = {sticker_indices[pair.marker] for pair in retained if pair.marker in sticker_indices}
        held_photos = {photo_indices[pair.photo] for pair in retained if pair.photo in photo_indices}
        free_stickers = set(range(len(sticker_names))) - {i for i, _ in fixed_indices} - held_stickers
        free_photos = set(range(len(photo_names))) - {j for _, j in fixed_indices} - held_photos
        return cls(sticker_names, photo_names,
                   np.array([stickers[name] for name in sticker_names], dtype=np.float64).reshape(-1, 3),
                   np.array([photos[name] for name in photo_names], dtype=np.float64).reshape(-1, 3),
                   fixed_indices, tuple(retained), free_stickers, free_photos)

    def fit_chosen_pairs(self, pairs, *, fixed_scale):
        """Fit a similarity to the chosen pairs of indices."""
        return fit_similarity(self.photos[[photo for _, photo in pairs]], self.stickers[[sticker for sticker, _ in pairs]],
                              fixed_scale=fixed_scale)


def _assign(data, transform, tolerance_mm):
    """Take the nearest one-to-one pairs among the unassigned readings."""
    stickers = np.asarray(sorted(data.free_stickers), dtype=np.int64)
    photos = np.asarray(sorted(data.free_photos), dtype=np.int64)
    if not len(stickers) or not len(photos):
        return []
    tree = cKDTree(data.stickers[stickers])
    moved = transform.apply(data.photos[photos])
    candidates = []
    for point_index, neighbours in enumerate(tree.query_ball_point(moved, tolerance_mm)):
        for sticker_index in neighbours:
            distance = np.linalg.norm(data.stickers[stickers[sticker_index]] - moved[point_index])
            candidates.append((float(distance), int(stickers[sticker_index]), int(photos[point_index])))
    candidates.sort()
    used_stickers, used_photos, pairs = set(), set(), []
    for distance, sticker, point in candidates:
        if sticker not in used_stickers and point not in used_photos:
            used_stickers.add(sticker)
            used_photos.add(point)
            pairs.append((sticker, point, distance))
    return pairs


def _refine(data, transform, options):
    """Alternate one-to-one matching with a fit that includes the fixed pairs."""
    for _ in range(_REFINEMENT_ROUNDS):
        pairs = _assign(data, transform, options.tolerance_mm)
        combined = [(i, j) for i, j, _ in pairs] + list(data.fixed)
        if len(combined) < 3:
            break
        revised = data.fit_chosen_pairs(combined, fixed_scale=options.fixed_scale)
        stable = (np.allclose(revised.rotation, transform.rotation, atol=1e-12)
                  and np.allclose(revised.translation, transform.translation, atol=1e-9)
                  and abs(revised.scale - transform.scale) < 1e-12)
        transform = revised
        if stable:
            break
    return transform, _assign(data, transform, options.tolerance_mm)


def _result(data, transform, options, matches, previous, competing) -> MatchResult:
    """Describe matched, retained and unmatched points in their recorded order."""
    notes = _notes(previous)
    sticker_names, photo_names = data.sticker_names, data.photo_names
    pairs = [
        MatchPair(photo_names[j], sticker_names[i], photo_coordinate_tuple(data.photos[j]),
                  round(float(np.linalg.norm(transform.apply(data.photos[j]) - data.stickers[i])), 6),
                  fixed=True, note=notes.get((photo_names[j], sticker_names[i]), ""))
        for i, j in data.fixed
    ]
    pairs += [
        MatchPair(photo_names[j], sticker_names[i], photo_coordinate_tuple(data.photos[j]), round(distance, 6),
                  note=notes.get((photo_names[j], sticker_names[i]), ""))
        for i, j, distance in sorted(matches, key=lambda match: photo_names[match[1]])
    ]
    pairs.extend(data.retained)
    left_stickers = sorted(data.free_stickers - {i for i, _, _ in matches})
    left_photos = sorted(data.free_photos - {j for _, j, _ in matches})
    best = len(matches) + len(data.fixed)
    warnings = _pair_warnings(data, transform, options, pairs, (left_stickers, left_photos), (best, competing))
    return MatchResult(
        similarity=transform, pairs=pairs, tolerance_mm=options.tolerance_mm, fixed_scale=options.fixed_scale,
        unmatched_photo=sorted(photo_names[j] for j in left_photos),
        unmatched_markers=sorted(sticker_names[i] for i in left_stickers),
        warnings=warnings, best_matches=best, second_matches=competing,
    )


def _pair_warnings(data, transform, options, pairs, unmatched, counts):
    left_stickers, left_photos = unmatched
    best, competing = counts
    limit = options.tolerance_mm
    near = limit * _NEAR_LIMIT_FRACTION if options.near_mm is None else options.near_mm
    warnings = []
    for pair in data.retained:
        if not pair.excluded:
            warnings.append(f"{pair.photo}–{pair.marker} (fixed): {_unresolved_why(pair, data)}; "
                            "exclude it or fix it to another sticker")
    for pair in pairs:
        if not pair.excluded and pair.distance_mm is not None and pair.distance_mm > near:
            warnings.append(f"{pair.photo}–{pair.marker}: {pair.distance_mm:.2f} mm apart, near the limit {limit:g} mm")
    if left_stickers and left_photos:
        tree = cKDTree(data.stickers[left_stickers])
        distances, indices = tree.query(transform.apply(data.photos[left_photos]))
        for point, (distance, sticker) in enumerate(zip(distances, indices)):
            if distance <= limit / _NEAR_LIMIT_FRACTION:
                photo_name = data.photo_names[left_photos[point]]
                sticker_name = data.sticker_names[left_stickers[sticker]]
                warnings.append(f"{photo_name} (not matched): {sticker_name} is {distance:.2f} mm away, "
                                f"just beyond the limit {limit:g} mm")
    if competing >= SYMMETRY_SHARE * best and best > 0:
        warnings.append(f"the layout may be symmetric: another overlay matches {competing} points against {best} "
                        "(check the pairs, or give 3 pairs by hand)")
    return warnings


def _unresolved_why(pair, data):
    if pair.photo not in data.photo_names:
        return f"point {pair.photo} not found"
    if pair.marker not in data.sticker_names:
        return f"sticker {pair.marker} not found"
    point = data.photos[data.photo_names.index(pair.photo)]
    return f"point {pair.photo} is not where it was ({np.linalg.norm(point - np.asarray(pair.photo_xyz)):.3f} mm off)"


def _resolves(p: MatchPair, llp: dict, photo: dict) -> bool:
    """The pair's point and sticker are there, and the point is the one it was made for."""
    if p.marker not in llp or p.photo not in photo:
        return False
    return p.photo_xyz is None or np.max(np.abs(np.asarray(photo[p.photo]) - p.photo_xyz)) <= PHOTO_SAME_POINT_MM


def _split_previous(previous: MatchResult | None, llp, photo):
    """``(fixed pairs to use, pairs carried over as they are)`` of the previous
    matches: excluded pairs, and fixed ones that no longer resolve (shown,
    never dropped)."""
    fixed, kept = [], []
    for p in previous.pairs if previous else []:
        if p.excluded:
            kept.append(p)
        elif p.fixed:
            (fixed if _resolves(p, llp, photo) else kept).append(p)
    return fixed, kept


def match_auto(
    llp: dict, photo: dict, *,
    tolerance_mm: float = PhotoMatchOptions.tolerance_mm,
    sigma_mm: float = PhotoMatchOptions.sigma_mm,
    fixed_scale: bool = PhotoMatchOptions.fixed_scale,
    previous: MatchResult | None = None,
    neighbours: int = PhotoMatchOptions.neighbours,
    max_hypotheses: int = PhotoMatchOptions.max_hypotheses,
    seed: int = PhotoMatchOptions.seed,
    near_mm: float | None = PhotoMatchOptions.near_mm,
    options: PhotoMatchOptions | None = None,
) -> MatchResult:
    """Match photogrammetry points to LLP stickers by their layout alone.

    ``llp``: ``{sticker: xyz}`` in the common frame (mm, see
    :func:`llp_sticker_points`); ``photo``: ``{point: xyz}`` in the
    photogrammetry frame. Triangles of near points whose side ratios agree
    (within what ``sigma_mm`` per point on both sides allows) give
    similarity hypotheses; the one that brings most points within
    ``tolerance_mm`` wins (RANSAC), is refitted on all of them, and every
    point is paired one-to-one with the nearest sticker within
    ``tolerance_mm``. ``fixed_scale``: scale 1 (the same units on both
    sides). ``previous``: its ``fixed`` pairs are kept and its ``excluded``
    ones stay out. A second overlay nearly as good is warned (symmetry).
    """
    if options is None:
        options = PhotoMatchOptions(
            tolerance_mm=tolerance_mm, sigma_mm=sigma_mm, fixed_scale=fixed_scale, near_mm=near_mm,
            neighbours=neighbours, max_hypotheses=max_hypotheses, seed=seed,
        )
    fixed, retained = _split_previous(previous, llp, photo)
    data = _PairingData.index_readings(llp, photo, ((pair.marker, pair.photo) for pair in fixed), retained)
    scored = []
    for transform in similarity_hypotheses(data.stickers, data.photos, options):
        hits = _assign(data, transform, options.tolerance_mm)
        scored.append((len(hits), transform, frozenset((sticker, point) for sticker, point, _ in hits)))
    if not scored:
        raise ValueError("no layout match found (too few points, or triangles too regular); give 3 pairs by hand")
    scored.sort(key=lambda candidate: -candidate[0])
    best_count, best_transform, best_pairs = scored[0]
    competing = _competing_overlay_size(best_pairs, scored[1:])
    if best_count < 3:
        raise ValueError(f"no layout match found (best overlay matches {best_count} points); give 3 pairs by hand")
    transform, pairs = _refine(data, best_transform, options)
    result = _result(data, transform, options, pairs, previous, competing)
    result.edits = list(previous.edits) if previous else []
    return result


def _competing_overlay_size(best, alternatives):
    """Find the strongest overlay that changes most of the best overlay's pairs."""
    best_by_photo = {photo: sticker for sticker, photo in best}
    best_by_sticker = {sticker: photo for sticker, photo in best}
    for count, _, pairs in alternatives:
        conflicts = sum(1 for sticker, photo in pairs
                        if (photo in best_by_photo and best_by_photo[photo] != sticker)
                        or (sticker in best_by_sticker and best_by_sticker[sticker] != photo))
        if conflicts > 0.5 * max(count, 1):
            return count
    return 0


def match_from_pairs(
    llp: dict, photo: dict, pairs, *,
    tolerance_mm: float = PhotoMatchOptions.tolerance_mm,
    fixed_scale: bool = PhotoMatchOptions.fixed_scale,
    previous: MatchResult | None = None,
    near_mm: float | None = PhotoMatchOptions.near_mm,
    options: PhotoMatchOptions | None = None,
    at: str | None = None,
) -> MatchResult:
    """Match from ``pairs`` given by hand (``(sticker, point)``, at least 3):
    their similarity, then every other point paired as in :func:`match_auto`.
    The given pairs are ``fixed``."""
    if options is None:
        options = PhotoMatchOptions(tolerance_mm=tolerance_mm, fixed_scale=fixed_scale, near_mm=near_mm)
    pairs = list(dict.fromkeys(tuple(p) for p in pairs))
    if len(pairs) < 3:
        raise ValueError("give at least 3 pairs (sticker, photogrammetry point)")
    for k in (0, 1):
        names = [p[k] for p in pairs]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"{'sticker' if k == 0 else 'point'} {', '.join(twice)} given twice")
    for m, p in pairs:
        if m not in llp:
            raise ValueError(f"no sticker {m!r} in the registered stickers")
        if p not in photo:
            raise ValueError(f"no photogrammetry point {p!r}")
    fixed, retained = _merge_fixed_pairs(previous, llp, photo, pairs)
    data = _PairingData.index_readings(llp, photo, fixed, retained)
    transform = data.fit_chosen_pairs(data.fixed, fixed_scale=options.fixed_scale)
    transform, matches = _refine(data, transform, options)
    result = _result(data, transform, options, matches, previous, 0)
    result.edits = list(previous.edits) if previous else []
    _record_manual_pins(result, previous, pairs, at)
    return result


def _merge_fixed_pairs(previous, stickers, photos, given):
    fixed, unresolved = _split_previous(previous, stickers, photos)
    by_sticker = dict(given)
    by_photo = {point: marker for marker, point in given}
    supplied = set(given)
    for pair in (*fixed, *(pair for pair in unresolved if pair.fixed and not pair.excluded)):
        if (pair.marker in by_sticker and by_sticker[pair.marker] != pair.photo
                or pair.photo in by_photo and by_photo[pair.photo] != pair.marker):
            raise ValueError(f"The given pair conflicts with the fixed pair {pair.photo}–{pair.marker}. "
                             "Unfix that pair first.")
    retained = list(dict.fromkeys([*((pair.marker, pair.photo) for pair in fixed), *given]))
    kept = [pair for pair in unresolved if (pair.marker, pair.photo) not in supplied
            and (not pair.excluded or (pair.photo not in by_photo and pair.marker not in by_sticker))]
    return retained, kept


def _record_manual_pins(result, previous, given, at):
    old = {pair.photo: pair for pair in previous.pairs} if previous is not None else {}
    supplied = set(given)
    changed = [pair for pair in result.pairs if (pair.marker, pair.photo) in supplied and pair != old.get(pair.photo)]
    if changed:
        result.edits.append({"at": at or edit_timestamp(), "op": "fix pairs", "target": [row.photo for row in changed],
                             "before": [None if row.photo not in old else _pair_edit_values(old[row.photo]) for row in changed],
                             "after": [_pair_edit_values(row) for row in changed]})


def _pair_edit_values(pair):
    return {"photo": pair.photo, "marker": pair.marker, "state": pair.state}


def _notes(previous: MatchResult | None) -> dict:
    return {(p.photo, p.marker): p.note for p in (previous.pairs if previous else []) if p.note}


# Noise of a registered sticker position (one point per sticker), for the matching's triangles.


def match_project(root: str | Path, params, *, pairs=None, near_mm=None, save=True) -> MatchResult:
    """Match the project's photogrammetry points to its stickers and save
    ``photogrammetry_matches.json``.

    The stickers are taken in the common frame of the last adjustment
    (``transforms.json``). ``pairs``: at least 3 ``(sticker, point)`` given
    by hand (:func:`match_from_pairs`), else automatic. Pairs fixed or
    excluded in the previous matches are kept. ``params``:
    :class:`cloudet.data.settings.RegistrationParams`.
    """

    with capture_reads(include_missing=True) as records:
        points = load_photogrammetry(root)
        if points is None or not points.used():
            raise ValueError("no photogrammetry points (import them first)")
        transforms = load_transforms(root)
        if not transforms:
            raise ValueError("no registration yet: Adjust first (the stickers are matched in its common frame)")
        markers = load_markers(root)
        llp = {} if markers is None else llp_sticker_points(markers, transforms)
        if len(llp) < 3:
            raise ValueError(f"only {len(llp)} registered sticker(s); at least 3 are needed")
        photo = {p.name: np.asarray(p.xyz) for p in points.used()}
        previous = load_matches(root)
    options = PhotoMatchOptions(
        tolerance_mm=float(params.photogrammetry_match_mm),
        fixed_scale=bool(params.photogrammetry_fixed_scale),
        near_mm=near_mm,
    )
    if not pairs:
        # The triangles' sides include the noise of both scan and photo points.
        noise = float(np.hypot(params.photogrammetry_sigma_mm, LLP_POINT_SIGMA_MM))
        options = replace(options, sigma_mm=noise)
    at = edit_timestamp()
    res = _calculate_matching(llp, photo, pairs, options, previous, at)
    if save:
        with project_writer(root):
            for record, previous_bytes in records.items():
                try:
                    current = read_bytes(record)
                except FileNotFoundError:
                    current = None
                if current != previous_bytes:
                    raise ValueError(f"{record.name} changed during matching. Match again.")
            inputs = record_inputs(root, records)
            action = record_operation("register.match.compute", values={
                "settings": asdict(options), "inputs": inputs, "at": at,
                "matching_version": matching_state_version(previous),
                "pairs": [list(pair) for pair in pairs or ()],
                "stickers": [(name, xyz.tolist()) for name, xyz in llp.items()],
                "photos": [(name, xyz.tolist()) for name, xyz in photo.items()],
            })
            with publish_project_actions(root, (action,), (matches_path(root),)) as provenance:
                save_matches(root, res, inputs=(*inputs, provenance))
    return res


def _calculate_matching(stickers, photos, pairs, options, previous, at):
    if pairs:
        return match_from_pairs(stickers, photos, pairs, options=options, previous=previous, at=at)
    return match_auto(stickers, photos, options=options, previous=previous)


def replay_matching(values, previous):
    """Repeat matching with its recorded measurements, choices and numerical settings."""
    return _calculate_matching(dict(values["stickers"]), dict(values["photos"]), values["pairs"],
                               PhotoMatchOptions(**values["settings"]), previous, values["at"])
