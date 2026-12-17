"""Compare two stored adjustments and describe their observations and weights."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.data.files import capture_reads
from cloudet.data.input_versions import INPUTS, InputSnapshot
from cloudet.data.solutions import SavedSolution, load_solutions
from cloudet.data.solution_catalogue import solution_doc
from cloudet.register.adjustment_inputs import (
    DIRECTIONAL_STICKER_SIGMAS, inputs_in_use, kinds_text, reference_text, weighted_sticker_sigma,
)
from cloudet.register.adjustment_observations import MarkerObservation, marker_observations
from cloudet.register.observation_prediction import ObservationPrediction
from cloudet.register.solution_align import aligned_moves, scan_box_points


KIND_WORDS = {"use_cones": "cones", "use_stickers": "stickers", "use_edges": "ICP overlaps",
              "use_photogrammetry": "photogrammetry"}
HOLD_WORDS = {"hold_sticker_normal": "sticker normal", "hold_sticker_tangent": "sticker in face",
              "hold_photogrammetry": "photogrammetry"}
CLASS_SIGMA_LABELS = {"markers": "cones", "markers:sticker:normal": "stickers normal",
                      "markers:sticker:tangent": "stickers in face", "edges": "ICP overlaps"}


def uses_text(doc: dict) -> str:
    """The observations used in the adjustment and whether it allowed cone shifts."""
    observations = kinds_text(doc)
    if (doc.get("params") or {}).get("cone_position_shifts"):
        return observations + " · cone shift"
    return observations


def left_out_text(doc: dict, sol: SavedSolution | None = None) -> str:
    """What a solution leaves out, short: overlaps left out by a decision, cones and stickers unticked (from its
    record), photogrammetry groups, scans."""
    p = doc.get("params") or {}
    parts = [f"overlap {'–'.join(s.replace('scan_', '') for s in e['scans'])}" for e in doc.get("excluded_edges") or []]
    marks = (sol.extra.get("left_out_markers") or []) if sol is not None else []
    for kind, word in (("cone", "cone"), ("sticker", "sticker")):
        mine = [m for m in marks if (m[2] == "sticker") == (kind == "sticker")]
        if mine:
            parts.append(f"{len(mine)} {word}{'s' if len(mine) > 1 else ''}" if len(mine) > 3 else
                         ", ".join(f"{m[1]}@{m[0].replace('scan_', '')}" for m in mine))
    if p.get("photogrammetry_exclude"):
        objects = p["photogrammetry_exclude"]
        labels = objects if isinstance(objects, str) else ", ".join(objects)
        parts.append(f"photo excluded: {labels}")
    parts += [f"scan {s}" for s in doc.get("excluded_scans") or []]
    return " · ".join(parts) or "—"


@dataclass(frozen=True)
class _ComparedReading:
    """One saved observation address shared by the report and prediction."""

    scan: str
    marker: str
    kind: str
    reading_id: str
    repeated: bool

    def omission_label(self):
        """Qualify the name when several readings use the same marker."""
        name = f"{self.kind} {self.marker} in {self.scan}"
        return f"{name} · reading {self.reading_id}" if self.repeated else name

    def matches_saved_reading(self, reading):
        """Use the saved reading ID when the adjustment recorded one."""
        return ((reading.scan, reading.marker, _marker_kind(reading.kind)) == (self.scan, self.marker, self.kind)
                and (not self.reading_id or reading.reading_id == self.reading_id))


def _marker_kind(kind):
    return "sticker" if kind == "sticker" else "cone"


def _used_markers(doc):
    """Group the saved readings by scan, marker name and kind."""
    readings = defaultdict(list)
    for row in doc.get("observations", []):
        readings[row["scan"], row["marker"], _marker_kind(row.get("kind"))].append(row.get("reading_id") or "")
    return readings


def _different_readings(keeping, leaving):
    """Find omitted readings where their identities can be resolved."""
    omitted, ambiguous = [], []
    for (scan, marker, kind), kept in sorted(keeping.items()):
        used = leaving.get((scan, marker, kind), ())
        if len(kept) == len(used) == 1 and not (kept[0] and used[0]):
            continue
        repeated = max(len(kept), len(used), len(set(kept) | set(used))) > 1
        if repeated and ("" in (*kept, *used) or len(kept) != len(set(kept)) or len(used) != len(set(used))):
            ambiguous.append((scan, marker, kind))
            continue
        omitted.extend(_ComparedReading(scan, marker, kind, identity, repeated) for identity in kept if identity not in used)
    return omitted, ambiguous


def _frame_text(doc: dict) -> str:
    return reference_text(doc) if doc else "—"


# ---------------------------------------------------------------------- Compare solutions


def _differs(first: dict, second: dict) -> list[tuple[str, str, str]]:
    """Describe the recorded choices that differ between the two adjustments."""
    first_params = first.get("params") or {}
    second_params = second.get("params") or {}
    differences = []
    for key, word in KIND_WORDS.items():
        first_uses = first_params.get(key, True)
        second_uses = second_params.get(key, True)
        if first_uses != second_uses:
            if key == "use_edges":
                differences.append((word, _overlap_use(first, first_uses), _overlap_use(second, second_uses)))
            else:
                differences.append((word, "used" if first_uses else "none", "used" if second_uses else "none"))
    first_omitted, second_omitted = left_out_text(first), left_out_text(second)
    if first_omitted != second_omitted:
        differences.append(("left out", first_omitted, second_omitted))
    differences.extend(_marker_choice_differences(first, second))
    first_frame, second_frame = _frame_text(first), _frame_text(second)
    if first_frame != second_frame:
        differences.append(("frame", first_frame, second_frame))
    first_held = _held_sigmas(first_params)
    second_held = _held_sigmas(second_params)
    if first_held != second_held:
        differences.append(("σ held", first_held, second_held))
    first_vce = bool(first_params.get("variance_components"))
    second_vce = bool(second_params.get("variance_components"))
    if first_vce != second_vce:
        differences.append(("weights", "estimated (VCE)" if first_vce else "as given",
                             "estimated (VCE)" if second_vce else "as given"))
    first_sigma = first_params.get("icp_shared_sigma_mm")
    second_sigma = second_params.get("icp_shared_sigma_mm")
    if first_sigma != second_sigma:
        before, after = ("not recorded" if sigma is None else f"{sigma} mm" for sigma in (first_sigma, second_sigma))
        differences.append(("shared ICP σ", before, after))
    if not differences and first_params != second_params:
        differences.append(("Registration settings", "", "differ"))
    return differences


def _held_sigmas(params):
    return ", ".join(word for key, word in HOLD_WORDS.items() if params.get(key)) or "none"


def _overlap_use(document, enabled):
    if not enabled:
        return "none"
    count = sum(1 for overlap in document.get("edges", []) if overlap.get("used"))
    return f"{count} used"


def _marker_choice_differences(first, second):
    first_markers, second_markers = _used_markers(first), _used_markers(second)
    only_first, unmatched_first = _different_readings(first_markers, second_markers)
    only_second, unmatched_second = _different_readings(second_markers, first_markers)
    unmatched_kinds = {kind for _, _, kind in (*unmatched_first, *unmatched_second)}
    for kind in ("cone", "sticker"):
        if not (_uses_marker_kind(first, kind) and _uses_marker_kind(second, kind)):
            continue
        added_first = [reading for reading in only_first if reading.kind == kind]
        added_second = [reading for reading in only_second if reading.kind == kind]
        first_count = sum(len(readings) for (_, _, group), readings in first_markers.items() if group == kind)
        second_count = sum(len(readings) for (_, _, group), readings in second_markers.items() if group == kind)
        if added_first or added_second or first_count != second_count:
            yield f"{kind}s used", _marker_use(first_count, added_first), _marker_use(second_count, added_second)
        if kind in unmatched_kinds:
            yield f"{kind} readings", "", "could not be compared by ID"


def _uses_marker_kind(document, kind):
    return (document.get("params") or {}).get(f"use_{kind}s", True)


def _marker_use(count, additional):
    if not additional:
        return str(count)
    names = ", ".join(f"{reading.marker}@{reading.scan}" for reading in additional[:4])
    return f"{count} (+ {names}{'…' if len(additional) > 4 else ''})"


def _sigmas(document: dict) -> dict:
    """Describe each observation class's uncertainty after weighting."""
    params = document.get("params") or {}
    sigmas = {}
    for kind, stats in (document.get("classes") or {}).items():
        word = CLASS_SIGMA_LABELS.get(kind, kind)
        if kind in DIRECTIONAL_STICKER_SIGMAS:
            sigma_um = weighted_sticker_sigma(kind, params, stats.get("weight_scale"), unit="µm")
            sigmas[word] = "not recorded" if sigma_um is None else f"{sigma_um:.0f} µm"
            continue
        weight = float(stats.get("weight_scale", 1.0))
        if kind == "markers":
            cone_sigmas = [row.get("sigma_mm") for row in document.get("observations", []) if row.get("kind") != "sticker"]
            prior_sigma = float(np.median(cone_sigmas)) if cone_sigmas else None
            sigmas[word] = (f"{prior_sigma * 1e3 / np.sqrt(weight):.0f} µm"
                            if prior_sigma else f"weight scale {weight:.3f}")
        elif kind == "photogrammetry" and params.get("hold_photogrammetry"):
            sigmas[word] = "held as given"
        else:  # σ per point (photogrammetry) or an information (overlaps): the factor on them
            sigmas[word] = f"as given × {1 / np.sqrt(weight):.2f}"
    return sigmas


def _overlap_label(pair) -> str:
    source, target = (scan.replace("scan_", "") for scan in pair)
    return f"overlap {source} ↔ {target}"


def _used_overlaps(document):
    return {(row["source"], row["target"]) for row in document.get("edges", []) if row.get("used")}


def _used_photo_points(document):
    return {row["name"] for row in (document.get("photogrammetry") or {}).get("points", [])}


def _omitted_observations(keeping, leaving):
    edges = sorted(_used_overlaps(keeping) - _used_overlaps(leaving))
    points = sorted(_used_photo_points(keeping) - _used_photo_points(leaving))
    omitted, ambiguous = _different_readings(_used_markers(keeping), _used_markers(leaving))
    marks = [reading for reading in omitted if _uses_marker_kind(leaving, reading.kind)]
    notes = [f"Repeated {kind} {marker} in {scan} could not be matched by reading ID."
             for scan, marker, kind in ambiguous if _uses_marker_kind(leaving, kind)]
    return edges, points, marks, " ".join(notes)


@dataclass(frozen=True)
class _ComparedAdjustment:
    """Bind a selected solution ID to the registration it produced."""

    solution_id: str
    document: dict

    def saved_weights(self):
        """Return the weights recorded by this adjustment."""
        classes = self.document.get("classes") or {}
        return {kind: float(stats["weight_scale"]) for kind, stats in classes.items()}


def _prediction_inputs(root, params, adjustment: _ComparedAdjustment):
    """Reload the inputs that a compared adjustment actually used."""
    with capture_reads(include_missing=True) as reads:
        used, inputs = inputs_in_use(root, params, adjustment.solution_id)
    InputSnapshot(Path(root), reads).require_observations(adjustment.document.get("observation_versions"))
    return used, inputs


def _predict_left_out(root, params, keeping: _ComparedAdjustment, leaving: _ComparedAdjustment, cancelled=None):
    """Test the omitted observations against an adjustment reconstructed from the remaining ones."""
    edges, points, marks, note = _omitted_observations(keeping.document, leaving.document)
    if not edges and not points and not marks:
        return [], note
    not_predicted = ([(_overlap_label(pair), None, "not predicted") for pair in edges]
                     + [(f"photogrammetry {name}", None, "not predicted") for name in points]
                     + [(reading.omission_label(), None, "not predicted") for reading in marks])
    try:
        leaving_params, leaving_inputs = _prediction_inputs(root, params, leaving)
        _, keeping_inputs = _prediction_inputs(root, params, keeping)
    except (ValueError, OSError) as error:
        return not_predicted, " ".join(part for part in (note, str(error)) if part)
    options = replace(leaving_inputs.options(leaving_params), initial_weights=leaving.saved_weights())
    adjustment = leaving_inputs.adjust(leaving_params, options=options)
    if cancelled is not None and cancelled():
        return [], ""
    prediction = ObservationPrediction(adjustment, keeping.saved_weights())
    rows = []
    adjusted_markers = [kind for kind in adjustment.kinds if isinstance(kind, MarkerObservation)]
    for reading in marks:
        test, reason = _test_omitted_marker(prediction, keeping_inputs, reading, adjusted_markers)
        rows.append((reading.omission_label(), test, reason))
    by_pair = {(edge.source, edge.target): edge for edge in keeping_inputs.edges}
    for pair in edges:
        edge = by_pair.get(pair)
        test = prediction.overlap_test(edge) if edge else None
        rows.append((_overlap_label(pair), test, "" if test is not None else "not predicted"))
    photo = keeping_inputs.photogrammetry
    for name in points:
        test, reason = None, "not predicted: no photogrammetry in it"
        if prediction.photogrammetry is not None and photo is not None and name in photo.names:
            index = photo.names.index(name)
            test = prediction.photo_test(photo.markers[index], photo, index)
            reason = "" if test is not None else "not predicted: its sticker is not in it"
        rows.append((f"photogrammetry {name}", test, reason))
    return rows, note


def _test_omitted_marker(prediction, inputs, omitted, adjusted_markers):
    if inputs.markers is None:
        return None, "not predicted"
    readings = [row for row in inputs.markers.observations if omitted.matches_saved_reading(row)]
    if len(readings) != 1:
        return None, "not predicted: the saved reading could not be identified"
    if any(omitted.matches_saved_reading(marker) for marker in adjusted_markers):
        return None, "not predicted"
    observations = replace(inputs.markers, observations=[replace(readings[0], use=True)])
    scans, enabled = {scan.id for scan in inputs.scans.scans}, {scan.id for scan in inputs.scans.enabled()}
    candidates = marker_observations(observations, scans, enabled, None)
    if not candidates:
        return None, "not predicted"
    try:
        test = prediction.marker_test(candidates[0])
    except (KeyError, ValueError):
        test = None
    return test, "" if test is not None else "not predicted"


def _alignment_inputs(root, first: dict, second: dict, *, cancelled=None) -> dict:
    """Load the poses and scan bounds, and find a shared reference scan."""
    first_poses = {scan: np.asarray(transform, float) for scan, transform in (first.get("transforms") or {}).items()}
    second_poses = {scan: np.asarray(transform, float) for scan, transform in (second.get("transforms") or {}).items()}
    scan_ids = set(first_poses) | set(second_poses)
    first_scans, second_scans = first.get("scans") or {}, second.get("scans") or {}
    centres = {scan: first_scans.get(scan, {}).get("center") or second_scans.get(scan, {}).get("center")
               for scan in scan_ids}
    fixed = next((document["reference"].get("scan") for document in (first, second)
                  if (document.get("reference") or {}).get("kind") == "scan"), None)
    if fixed not in first_poses or fixed not in second_poses:
        fixed = next((scan for scans in (first_scans, second_scans) for scan, data in scans.items()
                      if data.get("fixed") and scan in first_poses and scan in second_poses), None)
    points = scan_box_points(root, sorted(scan_ids), centres, cancelled=cancelled)
    return {"Ta": first_poses, "Tb": second_poses, "points": points,
            "centres": centres, "fixed": fixed}


def compare_solutions(root: str | Path, params, a: str, b: str, *, cancelled=None) -> dict | None:
    """Two solutions (ids; ``ACTIVE_SOLUTION`` for the one in use without a record). Returns, in the order shown:
    {"differs": [(what, in a, in b)], "moves": Aligned (each scan's difference after the two are put on each
    other by all scans; "align": what to align them again another way), "left_out": [{"leaver", "keeper", "rows":
    [(what, test, why)], "note"}], "sigmas": {word: (a, b)}, "inputs": [...]}.
    The observations one uses and the other leaves out are tested against the one that leaves them out (its
    prediction, Baarda), that solution adjusted again from its inputs and settings as Check does. The weights
    used for an overlap's prediction when the solution leaving them out uses none are the other's.
    Return None if cancelled while preparing the alignment."""
    solutions = {record.id: record for record in load_solutions(root)}
    first = solution_doc(root, a, solutions=solutions.values())
    second = solution_doc(root, b, solutions=solutions.values())
    report = {"a": a, "b": b, "differs": _differs(first, second), "left_out": []}
    report["align"] = _alignment_inputs(root, first, second, cancelled=cancelled)
    if cancelled is not None and cancelled():
        return None
    report["moves"] = aligned_moves(**report["align"])
    first_record, second_record = solutions.get(a), solutions.get(b)
    report["inputs"] = _compared_input_differences(first_record, second_record)
    first_adjustment = _ComparedAdjustment(a, first)
    second_adjustment = _ComparedAdjustment(b, second)
    for keeping, leaving in ((first_adjustment, second_adjustment), (second_adjustment, first_adjustment)):
        rows, note = _predict_left_out(root, params, keeping, leaving, cancelled)
        if not rows and not note:
            continue
        rows.sort(key=lambda row: (row[1] is None, row[1].p if row[1] is not None else 1.0))
        report["left_out"].append({
            "leaver": leaving.solution_id, "keeper": keeping.solution_id, "rows": rows, "note": note,
        })
    first_sigmas, second_sigmas = _sigmas(first), _sigmas(second)
    report["sigmas"] = {
        kind: (first_sigmas.get(kind, "not used"), second_sigmas.get(kind, "not used"))
        for kind in dict.fromkeys(list(first_sigmas) + list(second_sigmas))
    }
    return report


def _compared_input_differences(first, second):
    if first is None or second is None:
        return []
    earlier = first.extra.get("observation_versions")
    later = second.extra.get("observation_versions")
    if earlier is None or later is None:
        return []
    changed = {path for path in earlier.keys() | later.keys() if earlier.get(path) != later.get(path)}
    return [kind for kind, path in sorted(INPUTS.items()) if kind not in ("settings", "edge_exclusions")
            and any(item == path or item.startswith(path + "/") for item in changed)]
