"""Read the project objects, explicit plane assignments and registration inputs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE
from cloudet.data.marker_types import STICKER_CLASS
from cloudet.data.markers import load_markers
from cloudet.data.photo_tables import read_photogrammetry_csv
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.data.registration_files import load_registration
from cloudet.data.mark_assignment import assign_mark_planes, mark_sources
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects
from cloudet.data.overlap_files import read_overlap_index
from cloudet.data.references import load_references
from cloudet.data.reference_tables import import_table
from cloudet.data.input_versions import INPUTS, input_versions
from cloudet.data.solutions import check_solution, load_solutions, runs_left_behind

from cloudet.surfaces.mark_surfaces import mark_planes

__all__ = ["ObjectReportInputs", "object_report_inputs"]

_ONE_MICROMETRE_MM = Fraction(1, MICROMETRES_PER_MILLIMETRE)


@dataclass
class ObjectReportInputs:
    """Data used to write an object report."""

    root: Path
    photo_source: str
    photo: dict  # name -> xyz (photogrammetry frame)
    objects: Objects
    made_now: bool  # True when objects.json has not been created
    notes: list = field(default_factory=list)  # making the objects
    marks: list = field(default_factory=list)  # MarkPlane
    assignment: object = None
    mark_sources: dict = field(default_factory=dict)
    references: object = None
    reference_source: str = ""
    reference_checks: list = field(default_factory=list)
    reference_notes: list = field(default_factory=list)
    solutions: list = field(default_factory=list)  # (Solution, stale, checks)
    solution_notes: list = field(default_factory=list)  # e.g. objects/runs/ left behind
    run_estimate: dict | None = None
    photo_vs_project: dict | None = None
    problems: list = field(default_factory=list)  # what must hold across faces and does not (Objects.problems)


def _photo(root: Path, csv: str | Path | None) -> tuple[dict, str]:

    if csv is not None:
        return {p.name: np.asarray(p.xyz, float) for p in read_photogrammetry_csv(csv)}, str(csv)
    ps = load_photogrammetry(root)
    return ({} if ps is None else {p.name: np.asarray(p.xyz, float) for p in ps.points}), \
        "registration/photogrammetry.json"


def _within_reference_distance(first, second):
    # Compare the recorded decimal coordinates to keep the fixed boundary at translated origins.
    return all(abs(Fraction(str(left)) - Fraction(str(right))) <= _ONE_MICROMETRE_MM
               for left, right in zip(first, second))


def _matching_cone_readings(cones, readings):
    identified = defaultdict(list)
    for reading in readings:
        if reading.reading_id:
            identified[reading.reading_id].append(reading)
    paired_ids = {cone.reading_id for cone in cones if cone.reading_id in identified}
    same = sum(any(_within_reference_distance(cone.xyz, reading.xyz) for reading in identified[cone.reading_id])
               for cone in cones if cone.reading_id in paired_ids)
    remaining_cones = [cone for cone in cones if cone.reading_id not in paired_ids]
    remaining_readings = [reading for reading in readings if reading.reading_id not in paired_ids]
    if not remaining_cones or not remaining_readings:
        return same
    eligible = np.array([[(not cone.reading_id or not reading.reading_id)
                          and _within_reference_distance(cone.xyz, reading.xyz)
                          for reading in remaining_readings] for cone in remaining_cones])
    rows, columns = linear_sum_assignment(eligible, maximize=True)
    return same + int(eligible[rows, columns].sum())


def _matching_reference_count(cones, references):
    markers_by_point = defaultdict(list)
    readings_by_point = defaultdict(list)
    for cone in cones:
        markers_by_point[cone.scan, cone.marker].append(cone)
    for point in references.points:
        for reading in point.observations:
            if reading.kind != STICKER_CLASS and isinstance(reading.reading_id, str):
                readings_by_point[reading.scan, point.name].append(reading)
    return sum(_matching_cone_readings(markers, readings_by_point[key]) for key, markers in markers_by_point.items())


def _read_object_report_inputs(root: str | Path, *, photo_csv: str | Path | None = None) -> ObjectReportInputs:
    """Read the persisted objects, points and solutions for the report."""

    root = Path(root)
    photo, photo_src = _photo(root, photo_csv)
    objs = load_objects(root)
    v = ObjectReportInputs(root, photo_src, photo, objs if objs is not None else Objects(), objs is None)
    if photo_csv is not None:  # the table given against the project's own
        own, _ = _photo(root, None)
        common = sorted(set(own) & set(photo))
        d = [float(np.linalg.norm(own[n] - photo[n])) for n in common]
        v.photo_vs_project = {"project": len(own), "given": len(photo), "common": len(common),
                              "only_given": len(set(photo) - set(own)), "only_project": sorted(set(own) - set(photo)),
                              "max_mm": max(d) if d else None, "median_mm": float(np.median(d)) if d else None}

    # reference points
    scans = load_scans(root)
    scan_ids = [s.id for s in scans.scans] if scans is not None else []
    markers = load_markers(root)
    refs = load_references(root)
    if refs is not None:
        v.references, v.reference_source = refs, "objects/references.json"
    elif (root / "cones_import.csv").is_file():
        known = {o.marker for o in markers.observations} if markers is not None else None
        v.references, v.reference_checks = import_table(root / "cones_import.csv", scans=scan_ids, known_ids=known)
        v.reference_source = "cones_import.csv (no objects/references.json yet)"
    if markers is not None and v.references is not None:
        cones = [observation for observation in markers.observations if observation.kind != STICKER_CLASS]
        same = _matching_reference_count(cones, v.references)
        v.reference_notes.append(f"markers.json has {len(cones)} cone observations; {same} are the same as here "
                                 f"(1 µm), {len(cones) - same} not here or different")
    # solutions

    left = runs_left_behind(root)
    if left:
        v.solution_notes.append(left)
    saved = load_solutions(root)
    if any(entry.extra.get("observation_versions") is None for entry in saved):
        index = root / INPUTS["overlaps"] / "index.json"
        if index.is_file():
            try:
                read_overlap_index(index)
            except (OSError, ValueError) as error:
                v.solution_notes.append(f"overlaps: unreadable ({error})")
    for entry in saved:
        stale, checks = check_solution(root, entry)
        v.solutions.append((entry, stale, checks))
    if not v.solutions:
        v.run_estimate = _estimate(root)
    return v


def object_report_inputs(root: str | Path, *, photo_csv: str | Path | None = None) -> ObjectReportInputs:
    """Use the face memberships explicitly recorded in the objects."""

    view = _read_object_report_inputs(root, photo_csv=photo_csv)
    view.problems = view.objects.problems()
    view.marks = mark_planes(view.root, values=load_settings(view.root).rules)
    view.assignment = assign_mark_planes(view.objects, view.marks)
    view.mark_sources = mark_sources(view.objects, view.marks, view.assignment)
    return view


def _estimate(root: Path) -> dict | None:
    """No run record: the registration's transforms.json against its inputs' times — an estimate only (it holds
    no input versions)."""
    registration = load_registration(root)
    if registration is None:
        return None
    created = registration.get("created")
    if not created:
        return None
    t = datetime.fromisoformat(created).timestamp()
    newer = {}
    for kind, name in INPUTS.items():
        f = root / name
        if f.exists() and f.stat().st_mtime > t:
            newer[kind] = (str(f.relative_to(root)), datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(timespec="seconds"))
    return {"transforms_created": created, "inputs_newer": newer, "versions_now": input_versions(root)}
