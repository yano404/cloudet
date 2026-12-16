"""The text ``cloudet objects`` prints for a :class:`~cloudet.register.object_report_inputs.ObjectReportInputs`."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np
from cloudet.surfaces.level_proposals import largest_level_angle

if TYPE_CHECKING:
    # Load the record readers only when an object report is requested.
    from cloudet.register.object_report_inputs import ObjectReportInputs


def _source_text(source) -> str:
    if source.kind == "mark":
        return f"Mark plane {source.plane or f'p{source.plane_id}'}"
    return f"P = {len(source.region):,} points" if source.region is not None else "P (saved source)"


def _face_lines(face, indent: str) -> list[str]:
    head = f"{indent}{face.name}" + (f"  [{face.id}]" if face.id != face.name else "")
    head += f"  photogrammetry {len(face.photo)}" if face.photo else "  no photogrammetry"
    out = [head]
    by_scan = defaultdict(list)
    for source in face.sources:
        by_scan[source.scan].append(_source_text(source))
    for sid in sorted(by_scan, key=lambda x: (len(x), x)):
        out.append(f"{indent}    {sid}: " + "; ".join(by_scan[sid]))
    if not by_scan:
        out.append(f"{indent}    (no LLP source)")
    return out


def format_object_report(report: ObjectReportInputs) -> str:
    """Format the read-only CLI report covering objects, faces and references."""
    lines = []
    append = lines.append
    append(f"Project: {report.root}")
    append(f"Photogrammetry: {report.photo_source} ({len(report.photo)} points)")
    if report.photo_vs_project:
        c = report.photo_vs_project
        append(f"  against the project's registration/photogrammetry.json: {c['project']} points there, {c['common']} in both"
          + (f" (apart by median {c['median_mm']:.3f} mm, at most {c['max_mm']:.3f} mm)" if c["common"] else "")
          + f", {c['only_given']} only in the table given"
          + (f", only in the project: {', '.join(c['only_project'])}" if c['only_project'] else ""))
    append("Objects: " + ("none saved (objects/objects.json is not there)"
                     if report.made_now else "objects/objects.json"))
    append("")
    append("== Objects › faces › sources")
    for obj in report.objects.objects:
        number_of_points = sum(len(face.photo) for face in obj.faces)
        append(f"{obj.name}  [{obj.id}]  {len(obj.faces)} faces, photogrammetry {number_of_points}")
        for face in obj.faces:
            lines.extend(_face_lines(face, "  "))
    append(f"Unassigned  {len(report.objects.unassigned)} faces")
    for f in report.objects.unassigned:
        lines.extend(_face_lines(f, "  "))
    append("")
    append("== Stepped faces: splits proposed (a person applies them)")
    for p in report.objects.proposals:
        if largest_level_angle(p["levels"]) is None:
            kind = "tilt unavailable with fewer than two fitted planes"
        else:
            kind = "parallel planes (a step)" if p.get("parallel") else "NOT parallel (not a step; other faces?)"
        if p.get("levels_without_plane"):
            kind += "; levels without a plane of their own: " + \
                " / ".join(", ".join(x) for x in p["levels_without_plane"])
        append(f"{p['face']}: {p['status']}; {kind}")
        for lv in p["levels"]:
            fl = "—" if lv["flatness_mm"] is None else f"{lv['flatness_mm']:.2f} mm"
            an = "—" if lv["angle_deg"] is None else f"{lv['angle_deg']:.2f}°"
            append(f"    level at {lv['offset_mm']:+8.2f} mm: {', '.join(lv['photo'])}  (own plane: flat to {fl}, angle {an})")
        append("    each point's distance from the plane of the largest level: "
          + ", ".join(f"{n} {d:+.2f}" for n, d in p["distance_mm"].items()))
    if report.problems:
        append("")
        append("== PROBLEMS (what must hold across faces and does not)")
        for x in report.problems:
            append(f"- {x}")
    append("")
    append("== Notices (making the objects)")
    for n in report.notes or ["none"]:
        append(f"- {n}")
    append("")
    _add_reference_lines(report, append)
    _add_assignment_lines(report, append)
    _add_solution_lines(report, append)
    return "\n".join(lines) + "\n"


def _add_reference_lines(report, append):
    append("== Reference points")
    append(f"from {report.reference_source or '(none)'}")
    if report.references is not None:
        for point in report.references.points:
            world = "world: none (estimated)" if point.world is None else \
                f"world {point.world.xyz} used as {point.world.use}, covariance {'not in the file' if point.world.covariance is None else 'given'}"
            covs = Counter("not in the file" if o.covariance is None else
                           ("0" if not np.any(o.covariance) else "given") for o in point.observations)
            append(f"{point.name}: {len(point.observations)} scans ({', '.join(o.scan for o in point.observations)}); {world}; "
              f"covariance: " + ", ".join(f"{k} ×{n}" for k, n in covs.items()))
        levels = Counter(check.level for check in report.reference_checks)
        append(f"row checks: {levels.get('error', 0)} errors, {levels.get('notice', 0)} notices")
        kinds = Counter(c.text.split(": ", 1)[-1] for c in report.reference_checks)
        for t, n in kinds.most_common():
            append(f"  - {t} ×{n}")
    for n in report.reference_notes:
        append(f"- {n}")
    append("")


def _add_assignment_lines(report, append):
    assignment = report.assignment
    append(f"== Mark planes: {len(report.marks)} Register planes; assigned to a face: {len(assignment.given)}; "
      f"not given: {len(assignment.not_given)}")
    for m, why in sorted(assignment.not_given, key=lambda x: (x[1].split(' ')[0], x[0].scan, x[0].plane_id)):
        if m.circles:
            append(f"  {m.scan} {m.plane}: {why}")
    without_stickers = Counter(m.scan for m, why in assignment.not_given if not m.circles)
    if without_stickers:
        append(f"  no stickers found on it: {sum(without_stickers.values())} planes ("
          + ", ".join(f"{s} {n}" for s, n in sorted(without_stickers.items(), key=lambda x: (len(x[0]), x[0]))) + ")")
    for x in assignment.warnings:
        append(f"  WARNING {x}")
    append("")


def _add_solution_lines(report, append):
    append("== Solutions")
    for n in report.solution_notes:
        append(f"NOTE {n}")
    if report.solutions:
        for r, stale, checks in report.solutions:
            status = "inputs not recorded" if not checks else "STALE" if stale else "up to date"
            append(f"{r.id} ({r.created}): {status}")
            for c in checks:
                append(f"    {c.input}: {c.status} ({c.then.get('path')} → {c.now.get('path')})")
    else:
        append("no solution record (objects/solutions/ is not there): whether the current solution is stale cannot be told from "
          "input versions.")
        estimate = report.run_estimate
        if estimate:
            append(f"  estimate by file times only: registration/transforms.json made {estimate['transforms_created']};")
            if estimate["inputs_newer"]:
                for k, (p, t) in estimate["inputs_newer"].items():
                    append(f"    {k}: {p} changed after it ({t}) — possibly stale")
            else:
                append("    no input file changed after it")
            for k, d in estimate["versions_now"].items():
                append(f"    input {k}: {d.get('path')} sha256 {str(d.get('sha256'))[:12]}")
