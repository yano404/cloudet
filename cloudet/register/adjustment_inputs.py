"""What an adjustment is computed from: the kinds of observation the settings use, the accepted
edges, the reference, the scans left out (:class:`AdjustmentInputs`).

Keep the extra matching and Mark export dependencies on the paths that read those inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

from cloudet.data.files import project_reader
from cloudet.data.photo_exclusions import excluded_photo_points
from cloudet.data.photo_matches import Similarity, checked_pairs, load_matches, matches_path
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.registration_files import ACTIVE_SOLUTION
from cloudet.core.se3 import rotate_vector, transform_point
from cloudet.data.records import UnsupportedRecord
from cloudet.data.settings import (
    PositionRegistrationParams,
    RegistrationParams,
    registration_values,
    with_registration_changes,
)
from cloudet.register.adjust import adjust
from cloudet.register.adjustment_diagnostics import Adjustment
from cloudet.register.adjustment_types import AdjustOptions, PhotoObservations
from cloudet.register.icp import edge_from_icp
from cloudet.data.markers import MarkerSet, load_markers
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.scans import ScanSet, load_scans
from cloudet.data.markers import STICKER_CLASS
from cloudet.data.sticker_export_status import pending_export_message

from cloudet.register.overlaps import EdgeSet, load_edges
from cloudet.data.overlap_exclusions import exclusions_from_doc, load_edge_exclusions
from cloudet.data.registration_files import load_registration, transforms_path

__all__ = [
    "STICKER_CLASS_KEY",
    "OBSERVATION_KINDS",
    "observation_kinds",
    "kinds_text",
    "accepted_edges",
    "edge_acceptance",
    "edge_exclusions_in_use",
    "exclusions_for",
    "inputs_in_use",
    "PHOTO_REFERENCE",
    "reference_text",
    "photogrammetry_reference_problem",
    "AdjustmentInputs",
    "adjustment_inputs",
    "in_use",
    "edge_pairs_in_use",
    "with_sticker_sigmas",
    "DIRECTIONAL_STICKER_SIGMAS",
    "weighted_sticker_sigma",
    "held_classes",
]


STICKER_CLASS_KEY = "markers:sticker"
DIRECTIONAL_STICKER_SIGMAS = {
    f"{STICKER_CLASS_KEY}:normal": "sticker_sigma_normal_mm",
    f"{STICKER_CLASS_KEY}:tangent": "sticker_sigma_tangent_mm",
}


# The kinds of observation, in the order shown: (key, params field, label).
OBSERVATION_KINDS = (
    ("cones", "use_cones", "cones"),
    ("stickers", "use_stickers", "stickers"),
    ("edges", "use_edges", "ICP edges"),
    ("photogrammetry", "use_photogrammetry", "photogrammetry"),
)


def observation_kinds(params: RegistrationParams) -> dict[str, bool]:
    """``{kind: used}`` of the settings (keys of :data:`OBSERVATION_KINDS`)."""
    return {key: bool(getattr(params, name)) for key, name, _ in OBSERVATION_KINDS}


def kinds_text(doc: dict) -> str:
    """The kinds of observation an adjustment document used, as words ("cones, stickers, ICP edges")."""
    used = doc.get("used_observations")
    if used is None:
        return "all kinds"
    names = [label for key, _, label in OBSERVATION_KINDS if used.get(key)]
    text = ", ".join(names) if names else "nothing"
    if used.get("photogrammetry") and not used.get("stickers"):
        text += " (the photogrammetry has no stickers to hold on to)"
    return text


def adjusted_kinds_text(adjustment: Adjustment) -> str:
    """List the observation kinds represented in a completed fit."""
    marker_kinds = {row.kind for row in adjustment.observations}
    used = {
        "cones": bool(marker_kinds - {STICKER_CLASS}),
        "stickers": STICKER_CLASS in marker_kinds,
        "edges": bool(adjustment.edges),
        "photogrammetry": adjustment.photogrammetry is not None and bool(adjustment.photogrammetry.residuals),
    }
    return kinds_text({"used_observations": used})


def _markers_in_use(markers: MarkerSet | None, params: RegistrationParams) -> MarkerSet | None:
    """``markers`` with only the kinds the settings use (stickers / everything else = cones)."""
    if markers is None or (params.use_cones and params.use_stickers):
        return markers
    keep = [o for o in markers.observations
            if (params.use_stickers if o.kind == STICKER_CLASS else params.use_cones)]
    return replace(markers, observations=keep)


def edge_acceptance(rec, params: RegistrationParams, exclusions=(), *, positions=None) -> tuple[bool, str]:
    """Whether the pair's edge enters the adjustment, and why not: ICP's result and the settings
    (:meth:`EdgeRecord.acceptance`), then the overlaps left out by a decision (``exclusions``:
    :mod:`cloudet.data.overlap_exclusions`)."""
    pair = frozenset((rec.source, rec.target))
    if positions is not None and positions.get(rec.source, rec.source) == positions.get(rec.target, rec.target):
        return False, "same device position (shared pose)"
    for e in exclusions:
        if e.pair == pair:
            return False, e.why()
    return rec.acceptance(params)


def accepted_edges(edges: EdgeSet | None, params: RegistrationParams, *, exclusions, positions=None) -> tuple[list, dict]:
    """The adjustment's edges from the accepted pairwise results (with the
    surface-correlated ``icp_shared_sigma_mm`` in their information), and
    ``{pair: (accepted, why)}`` for every pair. The pairs of ``exclusions`` are left out: required, so that no
    caller picks edges without the overlaps left out by a decision (:func:`exclusions_for`)."""
    status: dict[tuple[str, str], tuple[bool, str]] = {}
    used_edges = []
    for pair, record in (edges.records.items() if edges else ()):
        accepted, reason = edge_acceptance(record, params, exclusions, positions=positions)
        status[pair] = (accepted, reason)
        if accepted:
            result = record.result
            information = (result.with_shared_sigma(params.icp_shared_sigma_mm)
                           if params.icp_shared_sigma_mm > 0 else None)
            used_edges.append(edge_from_icp(record.source, record.target, result, information=information))
    return used_edges, status


PHOTO_REFERENCE = "photogrammetry"


def reference_text(doc_or_reference) -> str:
    """The reference frame in words: of an adjustment document (its ``reference``) or a settings value."""
    if isinstance(doc_or_reference, dict):
        ref = doc_or_reference.get("reference") or {}
        if ref.get("kind") == PHOTO_REFERENCE:
            return "the photogrammetry frame"
        fixed = ref.get("scan") or next((s for s, d in (doc_or_reference.get("scans") or {}).items()
                                         if d.get("fixed")), None)
        return f"{fixed} fixed" if fixed else "?"
    if doc_or_reference == PHOTO_REFERENCE:
        return "the photogrammetry frame"
    return f"{doc_or_reference} fixed" if doc_or_reference else "the scan scans.json marks fixed"


def photogrammetry_reference_problem(root: str | Path, params: RegistrationParams) -> str:
    """Why the photogrammetry frame cannot be the reference with these settings ("" when it can)."""

    if not params.use_photogrammetry:
        return "the photogrammetry is not used (Use)"
    if not params.use_stickers:
        return "the stickers are not used (Use): the photogrammetry is tied to the scans through them"
    try:
        points, matches = load_photogrammetry(root), load_matches(root)
        excluded = excluded_photo_points(root, params.photogrammetry_exclude)
    except (OSError, ValueError) as e:
        return f"the photogrammetry cannot be read ({e})"
    if points is None:
        return "no photogrammetry points (Import CSV…)"
    if matches is None or len(matches.used_pairs()) < 3:
        return "fewer than 3 photogrammetry points matched to stickers (Match)"
    if excluded and sum(pair.photo not in excluded for pair in matches.used_pairs()) < 3:
        return "fewer than 3 matched photogrammetry points after excluding objects"
    if not params.photogrammetry_fixed_scale:
        return "its scale is not held (Hold scale): a frame needs the scans' scale"
    return ""


def _resolve_reference(scans: ScanSet, reference: str) -> ScanSet:
    """The scans with only the reference scan fixed (``reference`` a scan id; "" keeps scans.json's)."""
    if not reference or reference == PHOTO_REFERENCE:
        return scans
    s = scans.get(reference) if reference in {x.id for x in scans.scans} else None
    if s is None:
        raise ValueError(f"reference {reference!r}: no such scan")
    if not s.enabled:
        raise ValueError(f"reference {reference}: the scan is disabled")
    return replace(scans, scans=[replace(x, fixed=x.id == reference) for x in scans.scans])


def _photo_initial(root: Path, matches, anchor: str):
    """Choose the starting photogrammetry similarity in the anchor scan's exported frame."""
    try:
        saved_registration = load_registration(root)
    except (OSError, ValueError):
        saved_registration = None
    similarity = matches.similarity
    saved_similarity = ((saved_registration or {}).get("photogrammetry") or {}).get("similarity")

    try:  # matched since the adjustment in use (another CSV, other pairs): the matching's is the newer
        matches_newer = matches_path(root).stat().st_mtime_ns > transforms_path(root).stat().st_mtime_ns
    except OSError:
        matches_newer = False
    if saved_similarity and not matches_newer:
        similarity = Similarity(np.asarray(saved_similarity["rotation"], float),
                                np.asarray(saved_similarity["translation"], float), float(saved_similarity["scale"]))
    anchor_to_registered = ((saved_registration or {}).get("transforms") or {}).get(anchor)
    if anchor_to_registered is not None:
        registered_to_anchor = np.linalg.inv(np.asarray(anchor_to_registered, dtype=np.float64))
        similarity = Similarity(rotate_vector(registered_to_anchor, similarity.rotation),
                                transform_point(registered_to_anchor, similarity.translation), similarity.scale)
    return similarity


@dataclass
class AdjustmentInputs:
    """What an adjustment is computed from: the one choice of observations (the kinds the settings
    use, the scans left out, the accepted edges) and the reference, shared by Adjust and every
    re-adjustment."""

    scans: ScanSet
    markers: MarkerSet | None
    edges: list
    centers: dict | None
    photogrammetry: object | None
    edge_status: dict
    excluded: tuple[str, ...]
    photogrammetry_datum: bool = False
    edge_exclusions: tuple = ()  # the overlaps left out by a decision (recorded or for this run)

    def options(self, params: RegistrationParams) -> AdjustOptions:
        """Use the project's datum and weight settings for these observations."""
        return AdjustOptions(
            centers=self.centers, variance_components=params.variance_components,
            fixed_variance=held_classes(params), photogrammetry_datum=self.photogrammetry_datum,
            cone_position_shifts=params.cone_position_shifts,
        )

    def adjust(self, params: RegistrationParams, *, options: AdjustOptions | None = None,
               cancelled=None) -> Adjustment:
        """Estimate poses from the selected observations."""
        return adjust(self.scans, self.markers, self.edges, photogrammetry=self.photogrammetry,
                      options=self.options(params) if options is None else options, cancelled=cancelled)


def adjustment_inputs(root: str | Path, params: RegistrationParams, *,
                      exclude=(), exclude_edges=None, require_overlaps=False) -> AdjustmentInputs:
    """The adjustment's inputs from the project: the kinds of observation ``params`` uses, the
    accepted overlaps from the project, without the scans in ``exclude``
    and without the overlaps of ``exclude_edges`` (:class:`EdgeExclusion`; None: the project's record,
    ``registration/excluded_edges.json``)."""

    with project_reader(root):
        return _read_adjustment_inputs(root, params, exclude, exclude_edges, require_overlaps)


def _read_adjustment_inputs(root, params, exclude, exclude_edges, require_overlaps):
    root = Path(root)
    exclusions = tuple(load_edge_exclusions(root) if exclude_edges is None else exclude_edges)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    datum = params.reference == PHOTO_REFERENCE
    if datum:
        why = photogrammetry_reference_problem(root, params)
        if why:
            raise ValueError(f"the photogrammetry frame cannot be the reference: {why}")
    scans = _resolve_reference(scans, params.reference)
    anchor = next((s.id for s in scans.enabled() if s.fixed), None) or next((s.id for s in scans.enabled()), None)
    included_scans = scans
    excluded = tuple(s.id for s in scans.enabled() if s.id in set(exclude))
    if excluded:
        if not datum and any(s.fixed for s in scans.enabled() if s.id in excluded):
            raise ValueError("the reference (fixed) scan cannot be left out")
        scans = replace(scans, scans=[replace(s, enabled=False) if s.id in excluded else s for s in scans.scans])
    if message := pending_export_message(root):
        raise ValueError(message)
    markers = resolve_position_cones(load_markers(root), scans)
    if message := pending_export_message(root):
        raise ValueError(message)
    representatives = scans.position_representatives()
    multiple_positions = len(set(representatives.values())) > 1
    required = params if require_overlaps and params.use_edges and multiple_positions else None
    edges = load_edges(root, included_scans, required_for=required, exclude_scans=excluded) or EdgeSet()
    used_edges, status = accepted_edges(edges, params, exclusions=exclusions, positions=representatives)
    if not params.use_edges:
        used_edges = []
        status = {pair: (False, "edges not used") if accepted else (accepted, reason)
                  for pair, (accepted, reason) in status.items()}
    if excluded:
        used_edges = [edge for edge in used_edges if edge.source not in excluded and edge.target not in excluded]
        status = {pair: (False, "scan left out") if accepted and set(pair) & set(excluded) else (accepted, reason)
                  for pair, (accepted, reason) in status.items()}
    photo = None
    if params.use_stickers:  # it is tied to the scans through the stickers only
        photo = photogrammetry_observations(root, params, markers, anchor=anchor)
    return AdjustmentInputs(scans, _markers_in_use(with_sticker_sigmas(markers, params), params), used_edges,
                            edges.centers or None, photo, status, excluded, datum, exclusions)


def photogrammetry_observations(root: str | Path, params, markers, *, anchor=None) -> PhotoObservations | None:
    """Build observations and their covariance from the verified photo pairs."""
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
    covariance = np.zeros((3 * len(rows), 3 * len(rows)))
    for index, (point, _, _) in enumerate(rows):
        columns = slice(3 * index, 3 * index + 3)
        covariance[columns, columns] = points.covariance_of(point, params.photogrammetry_sigma_mm)
    return PhotoObservations(
        names=tuple(n for _, _, n in rows), markers=tuple(m for _, m, _ in rows),
        xyz=np.array([pt.xyz for pt, _, _ in rows]), covariance=covariance,
        initial=matches.similarity if anchor is None else _photo_initial(Path(root), matches, anchor),
        fixed_scale=bool(params.photogrammetry_fixed_scale),
    )


def in_use(root: str | Path, params: RegistrationParams, name: str = ACTIVE_SOLUTION) -> tuple[RegistrationParams, tuple[str, ...]]:
    """The settings and the scans left out of the adjustment in use (``transforms.json``; ``name``: a kept one's,
    ``transforms_<name>.json``), for the computations that adjust it again; ``params`` where it records none."""
    try:
        registration = load_registration(root, name)
    except UnsupportedRecord:
        raise
    except (OSError, ValueError):
        registration = None
    if not registration:
        return params, ()

    names = {f.name for f in fields(PositionRegistrationParams)}
    saved = {key: value for key, value in registration_values(registration.get("params") or {}).items()
             if key in names}
    if params.cone_position_shifts:
        saved.setdefault("cone_position_shifts", False)
    for _key, name, _label in OBSERVATION_KINDS[:3]:  # adjusted before the kinds were a choice: all used
        saved.setdefault(name, True)
    if "reference" not in saved:  # adjusted before the reference was a choice: the scan it held fixed
        saved["reference"] = next((scan for scan, row in (registration.get("scans") or {}).items()
                                  if row.get("fixed")), "")
    return with_registration_changes(params, saved), tuple(registration.get("excluded_scans") or ())


def edge_exclusions_in_use(root: str | Path, name: str = ACTIVE_SOLUTION):
    """The overlaps the adjustment in use left out (its ``transforms.json`` "excluded_edges": [] for one made
    before they were kept; ``name``: a kept one's), for the computations that adjust it again; None without an
    adjustment (they then take the project's record). A transforms.json that cannot be read raises (not taken
    as none)."""
    registration = load_registration(root, name)
    if not registration:
        return None
    return exclusions_from_doc(registration.get("excluded_edges") or [])


def exclusions_for(root: str | Path, name: str = ACTIVE_SOLUTION) -> list:
    """The overlaps a re-adjustment of the project leaves out: the adjustment in use's (``name``: a kept
    one's), else (none yet) the project's record. The one choice for every computation that adjusts the
    project again."""
    used = edge_exclusions_in_use(root, name)
    return load_edge_exclusions(root) if used is None else used


def inputs_in_use(root: str | Path, params: RegistrationParams,
                  name: str = ACTIVE_SOLUTION) -> tuple[RegistrationParams, AdjustmentInputs]:
    """The settings and the inputs of the adjustment in use (its settings, scans and overlaps left out; ``name``:
    a kept one's), for the computations that adjust it again (Check, the faces' re-adjustments, Compare)."""
    used, excluded = in_use(root, params, name)
    return used, adjustment_inputs(root, used, exclude=excluded, exclude_edges=exclusions_for(root, name))


def edge_pairs_in_use(root: str | Path, params: RegistrationParams) -> set[frozenset]:
    """The scan pairs whose ICP edge the adjustment in use used (its ``transforms.json`` says;
    without one, those ``params`` would accept)."""
    try:
        registration = load_registration(root)
    except (OSError, ValueError):
        registration = None
    if registration and "edges" in registration:
        return {frozenset((edge["source"], edge["target"])) for edge in registration["edges"] if edge.get("used")}
    return {frozenset((edge.source, edge.target)) for edge in adjustment_inputs(root, params).edges}


def with_sticker_sigmas(markers: MarkerSet | None, params: RegistrationParams) -> MarkerSet | None:
    """``markers`` with the settings' sticker noise (along the normal, in the
    face) on every sticker that has a normal: the settings are the one source
    of it (markers.json does not keep it for stickers)."""
    if markers is None:
        return None
    sn, st = float(params.sticker_sigma_normal_mm), float(params.sticker_sigma_tangent_mm)
    return replace(markers, observations=[
        replace(o, sigma_n_mm=sn, sigma_t_mm=st)
        if o.kind == STICKER_CLASS and o.normal is not None else o
        for o in markers.observations
    ])


def held_classes(params: RegistrationParams) -> tuple[str, ...]:
    """Variance classes that estimation leaves as given (both parts held:
    the whole sticker class, stickers without a normal too)."""
    if not params.variance_components:
        return ()
    photo = ("photogrammetry",) if params.hold_photogrammetry else ()
    if params.hold_sticker_normal and params.hold_sticker_tangent:
        return (STICKER_CLASS_KEY,) + photo
    return tuple(f"{STICKER_CLASS_KEY}:{part}" for part, held in
                 (("normal", params.hold_sticker_normal), ("tangent", params.hold_sticker_tangent)) if held) + photo


def weighted_sticker_sigma(kind: str, settings: dict, weight: float | None, *, unit: str) -> float | None:
    """Convert the recorded setting to the requested unit before applying its weight."""
    sigma = settings.get(DIRECTIONAL_STICKER_SIGMAS[kind])
    if sigma is None or weight is None:
        return None
    if not np.isfinite(sigma) or not np.isfinite(weight) or sigma <= 0 or weight <= 0:
        return None
    scale = {"mm": 1.0, "µm": 1e3}[unit]
    return float((sigma * scale) / np.sqrt(weight))
