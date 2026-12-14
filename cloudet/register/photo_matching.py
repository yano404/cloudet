"""Photogrammetry points: the file, matching them to the LLP stickers, and the
observations they give the joint adjustment.

Photogrammetry measures the centre of each sticker's silver dot (no target
thickness correction), the same point as a sticker's ``xyz`` in
``markers.json`` version 3. Its frame has nothing to do with the scans'
(origin, axes and even scale differ), and its point names are its own, so
the stickers are matched by the layout of the points alone (see
:func:`match_auto`).

Files::

    <root>/registration/
      photogrammetry.json          the points (mm, the photogrammetry frame)
      photogrammetry_matches.json  which point is which sticker, and the similarity

``photogrammetry.json``::

    {"version": 1, "units": "mm", "sigma_mm": 0.2,
     "points": [{"name": "P7", "xyz": [..], "sigma_mm": 0.15},
                {"name": "P8", "xyz": [..], "covariance": [[..], [..], [..]], "use": false, "note": ".."}]}

``units`` may be ``mm`` (written), ``cm``, ``m``, ``um`` or ``in``: coordinates
are read in mm. Sigmas and covariances are always mm / mm².

Load the spatial or adjustment routines only when using them to match points.
"""

from __future__ import annotations

from pathlib import Path

from dataclasses import dataclass, replace

import numpy as np

from cloudet.data.markers import load_markers
from cloudet.data.photo_exclusions import excluded_photo_points
from cloudet.data.registration_files import load_transforms
from cloudet.register.constants import (
    LLP_POINT_SIGMA_MM,
    SYMMETRY_SHARE,
)
from cloudet.core.se3 import transform_point
from cloudet.data.files import capture_reads, project_writer, read_bytes
from cloudet.data.constants import PHOTO_MATCH_MM, PHOTO_SAME_POINT_MM
from cloudet.data.photo_matches import (
    MatchPair,
    MatchResult,
    Similarity,
    photo_coordinate_tuple,
    checked_pairs,
    load_matches,
    save_matches,
)
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry
from cloudet.data.records import edit_timestamp, record_inputs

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
    "photogrammetry_observations",
    "save_matches",
]


from cloudet.register.photo_similarity import (
    fit_similarity,
)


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


# a pair this close to the limit (share of it), or a point left out this close, is warned
NEAR_LIMIT = 0.7
# a second overlay with this share of the best one's matches: the layout may be symmetric
# a point whose coordinates moved by more than this (mm) is not the point a pair was made for


def _triangles(P: np.ndarray, k: int):
    """Triangles of each point with pairs of its ``k`` nearest neighbours:
    ``(i, j, l)`` index triples, the vertices ordered by the length of the
    side opposite them (shortest first), and the sorted side lengths."""
    from scipy.spatial import cKDTree

    if len(P) < 3:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    _, nn = cKDTree(P).query(P, k=min(k + 1, len(P)))
    tris = set()
    for i, row in enumerate(nn):
        nb = [int(j) for j in row[1:]]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                tris.add(tuple(sorted((i, nb[a], nb[b]))))
    T = np.array(sorted(tris), dtype=np.int64).reshape(-1, 3)
    # side opposite each vertex
    opp = np.stack([np.linalg.norm(P[T[:, 1]] - P[T[:, 2]], axis=1),
                    np.linalg.norm(P[T[:, 0]] - P[T[:, 2]], axis=1),
                    np.linalg.norm(P[T[:, 0]] - P[T[:, 1]], axis=1)], axis=1)
    order = np.argsort(opp, axis=1)
    return np.take_along_axis(T, order, axis=1), np.take_along_axis(opp, order, axis=1)


def _assign(A: np.ndarray, B: np.ndarray, S: Similarity, tol: float, free_a, free_b) -> list[tuple[int, int, float]]:
    """One-to-one ``(a, b, distance)`` of B (moved by S) to A within ``tol``,
    nearest first, among the free indices."""
    from scipy.spatial import cKDTree

    fa, fb = np.asarray(sorted(free_a), dtype=np.int64), np.asarray(sorted(free_b), dtype=np.int64)
    if not len(fa) or not len(fb):
        return []
    tree = cKDTree(A[fa])
    moved = S.apply(B[fb])
    cand = []
    for jb, nbrs in enumerate(tree.query_ball_point(moved, tol)):
        for ia in nbrs:
            cand.append((float(np.linalg.norm(A[fa[ia]] - moved[jb])), int(fa[ia]), int(fb[jb])))
    cand.sort()
    used_a, used_b, out = set(), set(), []
    for d, a, b in cand:
        if a not in used_a and b not in used_b:
            used_a.add(a)
            used_b.add(b)
            out.append((a, b, d))
    return out


def _refine(A, B, S, tol, free_a, free_b, fixed, fixed_scale, rounds=10):
    """Alternate one-to-one matching and the similarity of the matched (and fixed) pairs."""
    pairs = []
    for _ in range(rounds):
        pairs = _assign(A, B, S, tol, free_a, free_b)
        both = [(a, b) for a, b, _ in pairs] + list(fixed)
        if len(both) < 3:
            break
        new = fit_similarity(B[[b for _, b in both]], A[[a for a, _ in both]], fixed_scale=fixed_scale)
        if (np.allclose(new.rotation, S.rotation, atol=1e-12) and np.allclose(new.translation, S.translation, atol=1e-9)
                and abs(new.scale - S.scale) < 1e-12):
            S = new
            break
        S = new
    return S, _assign(A, B, S, tol, free_a, free_b)


def _hypotheses(A, B, tol_side, fixed_scale, k, max_hypotheses, seed):
    """Similarities from triangles of A and B whose side ratios (and, with a
    fixed scale, lengths) agree."""
    from scipy.spatial import cKDTree

    ta, la = _triangles(A, k)
    tb, lb = _triangles(B, k)
    if not len(ta) or not len(tb):
        return []

    def usable(L, scale_tol):
        c = L[:, 2]
        return ((L[:, 0] / c > 0.25) & ((L[:, 1] - L[:, 0]) > 2 * scale_tol)
                & ((L[:, 2] - L[:, 1]) > 2 * scale_tol))

    ka = usable(la, tol_side)
    # B's lengths are in its own units: its side tolerance in those units is
    # unknown before the scale is; use the same share of its longest side.
    rel = tol_side / np.median(la[:, 2])
    kb = usable(lb, rel * np.median(lb[:, 2]))
    ta, la, tb, lb = ta[ka], la[ka], tb[kb], lb[kb]
    if not len(ta) or not len(tb):
        return []
    da = la[:, :2] / la[:, 2:]
    db = lb[:, :2] / lb[:, 2:]
    radius = 3.0 * tol_side / la[:, 2]  # ratio error from the sides' error
    tree = cKDTree(db)
    cand = []
    for i, js in enumerate(tree.query_ball_point(da, radius)):
        for j in js:
            if fixed_scale and abs(la[i, 2] - lb[j, 2]) > 3.0 * tol_side:
                continue
            cand.append((i, j))
    rng = np.random.default_rng(seed)
    if len(cand) > max_hypotheses:
        cand = [cand[k] for k in rng.choice(len(cand), max_hypotheses, replace=False)]
    out = []
    for i, j in cand:
        try:
            S = fit_similarity(B[tb[j]], A[ta[i]], fixed_scale=fixed_scale)
        except ValueError:  # a flat triangle (a + b ≈ c) fixes no rotation
            continue
        if S.scale > 0 and np.all(np.linalg.norm(S.apply(B[tb[j]]) - A[ta[i]], axis=1) < 3.0 * tol_side):
            out.append(S)
    return out


def _result(names_a, names_b, A, B, S, tol, pairs, fixed_pairs, kept, fixed_scale, best, second,
            notes=None, near_mm=None) -> MatchResult:
    """The result of a matching, with its warnings. ``kept``: pairs of the
    previous matches carried over as they are (excluded ones, and fixed
    ones that no longer resolve). ``notes``: (point, sticker) -> the note
    the previous matches gave that pair (kept on the same pair)."""
    from scipy.spatial import cKDTree

    notes = notes or {}
    out_pairs = [MatchPair(names_b[b], names_a[a], photo_coordinate_tuple(B[b]), round(float(np.linalg.norm(S.apply(B[b]) - A[a])), 6),
                           fixed=True, note=notes.get((names_b[b], names_a[a]), "")) for a, b in fixed_pairs]
    out_pairs += [MatchPair(names_b[b], names_a[a], photo_coordinate_tuple(B[b]), round(d, 6),
                            note=notes.get((names_b[b], names_a[a]), ""))
                  for a, b, d in sorted(pairs, key=lambda t: names_b[t[1]])]
    out_pairs += list(kept)
    matched_a = {a for a, _, _ in pairs} | {a for a, _ in fixed_pairs}
    matched_b = {b for _, b, _ in pairs} | {b for _, b in fixed_pairs}
    held_a = {p.marker for p in kept}
    held_b = {p.photo for p in kept}
    left_a = [i for i in range(len(A)) if i not in matched_a and names_a[i] not in held_a]
    left_b = [j for j in range(len(B)) if j not in matched_b and names_b[j] not in held_b]
    near = tol * NEAR_LIMIT if near_mm is None else near_mm
    warnings = []
    for p in kept:
        if not p.excluded:
            warnings.append(f"{p.photo}–{p.marker} (fixed): {_unresolved_why(p, names_a, names_b, B)}; "
                            "exclude it or fix it to another sticker")
    for p in out_pairs:
        if not p.excluded and p.distance_mm is not None and p.distance_mm > near:
            warnings.append(f"{p.photo}–{p.marker}: {p.distance_mm:.2f} mm apart, near the limit {tol:g} mm")
    if left_a and left_b:
        tree = cKDTree(A[left_a])
        d, ia = tree.query(S.apply(B[left_b]))
        for jb, (dist, i) in enumerate(zip(d, ia)):
            if dist <= tol / NEAR_LIMIT:
                warnings.append(f"{names_b[left_b[jb]]} (not matched): {names_a[left_a[i]]} is {dist:.2f} mm away, "
                                f"just beyond the limit {tol:g} mm")
    if second >= SYMMETRY_SHARE * best and best > 0:
        warnings.append(f"the layout may be symmetric: another overlay matches {second} points against {best} "
                        "(check the pairs, or give 3 pairs by hand)")
    return MatchResult(
        similarity=S, pairs=out_pairs, tolerance_mm=tol, fixed_scale=fixed_scale,
        unmatched_photo=sorted(names_b[j] for j in left_b), unmatched_markers=sorted(names_a[i] for i in left_a),
        warnings=warnings, best_matches=best, second_matches=second,
    )


def _unresolved_why(p: MatchPair, names_a, names_b, B) -> str:
    if p.photo not in names_b:
        return f"point {p.photo} not found"
    if p.marker not in names_a:
        return f"sticker {p.marker} not found"
    xyz = B[names_b.index(p.photo)]
    return f"point {p.photo} is not where it was ({np.linalg.norm(xyz - np.asarray(p.photo_xyz)):.3f} mm off)"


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


@dataclass(frozen=True)
class PhotoMatchOptions:
    """Choose the search, scale and distance limits for photogrammetry pairing."""

    tolerance_mm: float = PHOTO_MATCH_MM
    sigma_mm: float = 0.3
    fixed_scale: bool = False
    neighbours: int = 7
    max_hypotheses: int = 4000
    seed: int = 0
    near_mm: float | None = None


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
    names_a, names_b = list(llp), list(photo)
    A = np.array([llp[n] for n in names_a], dtype=np.float64).reshape(-1, 3)
    B = np.array([photo[n] for n in names_b], dtype=np.float64).reshape(-1, 3)
    ia, ib = {n: i for i, n in enumerate(names_a)}, {n: j for j, n in enumerate(names_b)}
    fixed, kept = _split_previous(previous, llp, photo)
    fixed_idx = [(ia[p.marker], ib[p.photo]) for p in fixed]
    free_a = set(range(len(A))) - {a for a, _ in fixed_idx} - {ia[p.marker] for p in kept if p.marker in ia}
    free_b = set(range(len(B))) - {b for _, b in fixed_idx} - {ib[p.photo] for p in kept if p.photo in ib}
    tol_side = float(np.sqrt(2.0) * options.sigma_mm)

    scored = []
    for S in _hypotheses(A, B, tol_side, options.fixed_scale, options.neighbours, options.max_hypotheses, options.seed):
        hits = _assign(A, B, S, options.tolerance_mm, free_a, free_b)
        scored.append((len(hits), S, frozenset((a, b) for a, b, _ in hits)))
    if not scored:
        raise ValueError("no layout match found (too few points, or triangles too regular); give 3 pairs by hand")
    scored.sort(key=lambda t: -t[0])
    best_n, best_S, best_set = scored[0]
    second = _competing_overlay_size(best_set, scored[1:])
    if best_n < 3:
        raise ValueError(f"no layout match found (best overlay matches {best_n} points); give 3 pairs by hand")
    S, pairs = _refine(A, B, best_S, options.tolerance_mm, free_a, free_b, fixed_idx, options.fixed_scale)
    res = _result(names_a, names_b, A, B, S, options.tolerance_mm, pairs, fixed_idx, kept, options.fixed_scale,
                  len(pairs) + len(fixed_idx), second, _notes(previous), options.near_mm)
    res.edits = list(previous.edits) if previous else []
    return res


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
    names_a, names_b = list(llp), list(photo)
    A = np.array([llp[n] for n in names_a], dtype=np.float64).reshape(-1, 3)
    B = np.array([photo[n] for n in names_b], dtype=np.float64).reshape(-1, 3)
    ia, ib = {n: i for i, n in enumerate(names_a)}, {n: j for j, n in enumerate(names_b)}
    retained, kept = _merge_fixed_pairs(previous, llp, photo, pairs)
    fixed_idx = [(ia[marker], ib[point]) for marker, point in retained]
    S = fit_similarity(B[[b for _, b in fixed_idx]], A[[a for a, _ in fixed_idx]], fixed_scale=options.fixed_scale)
    free_a = set(range(len(A))) - {a for a, _ in fixed_idx} - {ia[p.marker] for p in kept if p.marker in ia}
    free_b = set(range(len(B))) - {b for _, b in fixed_idx} - {ib[p.photo] for p in kept if p.photo in ib}
    S, found = _refine(A, B, S, options.tolerance_mm, free_a, free_b, fixed_idx, options.fixed_scale)
    res = _result(names_a, names_b, A, B, S, options.tolerance_mm, found, fixed_idx, kept, options.fixed_scale,
                  len(found) + len(fixed_idx), 0, _notes(previous), options.near_mm)
    res.edits = list(previous.edits) if previous else []
    _record_manual_pins(res, previous, pairs)
    return res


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


def _record_manual_pins(result, previous, given):
    old = {pair.photo: pair for pair in previous.pairs} if previous is not None else {}
    supplied = set(given)
    changed = [pair for pair in result.pairs if (pair.marker, pair.photo) in supplied and pair != old.get(pair.photo)]
    if changed:
        result.edits.append({"at": edit_timestamp(), "op": "fix pairs", "target": [row.photo for row in changed],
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
    if pairs:
        res = match_from_pairs(llp, photo, pairs, options=options, previous=previous)
    else:  # The triangles' sides include the noise of both the photos and the stickers.
        noise = float(np.hypot(params.photogrammetry_sigma_mm, LLP_POINT_SIGMA_MM))
        res = match_auto(llp, photo, options=replace(options, sigma_mm=noise), previous=previous)
    if save:
        with project_writer(root):
            for record, previous_bytes in records.items():
                try:
                    current = read_bytes(record)
                except FileNotFoundError:
                    current = None
                if current != previous_bytes:
                    raise ValueError(f"{record.name} changed during matching. Match again.")
            save_matches(root, res, inputs=record_inputs(root, records))
    return res


def photogrammetry_observations(root: str | Path, params, markers):
    """The adjustment's photogrammetry observations
    (:class:`cloudet.register.adjust.PhotoObservations`) from the
    project's points and matches, or None (not used, no files, or every pair
    excluded). A used pair whose point is gone, not used or not where it was
    matched (re-imported, renumbered), or whose sticker is no longer a used
    sticker, is not silently dropped: ValueError, Match again. Points
    without a sigma get the file's, else ``params.photogrammetry_sigma_mm``."""
    from cloudet.register.adjust import PhotoObservations

    if not params.use_photogrammetry:
        return None
    points, matches = load_photogrammetry(root), load_matches(root)
    if points is None or matches is None:
        return None
    rows = checked_pairs(points, matches, markers)
    left_out = excluded_photo_points(root, params.photogrammetry_exclude)
    rows = [row for row in rows if row[2] not in left_out]
    if not rows:
        return None
    C = np.zeros((3 * len(rows), 3 * len(rows)))
    for i, (pt, _m, _n) in enumerate(rows):
        C[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = points.covariance_of(pt, params.photogrammetry_sigma_mm)
    return PhotoObservations(
        names=tuple(n for _, _, n in rows), markers=tuple(m for _, m, _ in rows),
        xyz=np.array([pt.xyz for pt, _, _ in rows]), covariance=C,
        initial=matches.similarity, fixed_scale=bool(params.photogrammetry_fixed_scale),
    )
