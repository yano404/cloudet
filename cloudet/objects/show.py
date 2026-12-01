"""The text ``cloudet objects`` prints for a :class:`~cloudet.objects.project.ProjectView`."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

__all__ = ["format_view"]


def _src(s, counts) -> str:
    if s.kind == "mark":
        g = s.group or f"group {s.group_id}"
        return f"Mark {g}" + (f" p{s.plane_index}" if s.plane_index else "") + " (given by name in faces.json)"
    parts = [f"{len(s.region):,} points"] if s.region is not None else []
    for _ph, g, k, _fp in s.refs:
        n = counts.get((s.scan, g, k))
        parts.append(f"measure group {g} p{k}" + (f" ({n:,} inliers)" if n is not None else ""))
    return "P = " + " ∪ ".join(parts)


def _face_lines(f, v, ind: str) -> list[str]:
    head = f"{ind}{f.name}" + (f"  [{f.id}]" if f.id != f.name else "")
    head += f"  photogrammetry {len(f.photo)}" if f.photo else "  no photogrammetry"
    out = [head]
    by_scan = defaultdict(list)
    for s in v.mark_sources.get(f.id, []):
        by_scan[s.scan].append(f"Mark {s.group or s.group_id}" + (f" p{s.plane_index}" if s.plane_index else "")
                               + " (by its stickers)")
    for s in f.sources:
        by_scan[s.scan].append(_src(s, v.pick_counts))
    for sid in sorted(by_scan, key=lambda x: (len(x), x)):
        out.append(f"{ind}    {sid}: " + "; ".join(by_scan[sid]))
    if not by_scan:
        out.append(f"{ind}    (no LLP source)")
    for m in f.made.get("faces.json", []) if isinstance(f.made, dict) else []:
        st = {k: (f"{len(x)} names" if k == "stickers" else x) for k, x in (m.get("settings") or {}).items()}
        out.append(f"{ind}    from faces.json {m['name']!r} ({m['how']}; {len(m.get('members', []))} members)"
                   + (f", settings {st}" if st else ""))
    return out


def format_view(v) -> str:
    L = []
    w = L.append
    w(f"Project: {v.root}")
    w(f"Photogrammetry: {v.photo_source} ({len(v.photo)} points)")
    if v.photo_vs_project:
        c = v.photo_vs_project
        w(f"  against the project's registration/photogrammetry.json: {c['project']} points there, {c['common']} in both"
          + (f" (apart by median {c['median_mm']:.3f} mm, at most {c['max_mm']:.3f} mm)" if c["common"] else "")
          + f", {c['only_given']} only in the table given"
          + (f", only in the project: {', '.join(c['only_project'])}" if c['only_project'] else ""))
    w("Objects: " + ("none saved (objects/objects.json is not there) — made now from the names, faces.json migrated"
                     if v.made_now else "objects/objects.json"))
    w("")
    w("== Objects › faces › sources")
    for o in v.objects.objects:
        nph = sum(len(f.photo) for f in o.faces)
        w(f"{o.name}  [{o.id}]  {len(o.faces)} faces, photogrammetry {nph}")
        for f in o.faces:
            L.extend(_face_lines(f, v, "  "))
    w(f"Unassigned  {len(v.objects.unassigned)} faces")
    for f in v.objects.unassigned:
        L.extend(_face_lines(f, v, "  "))
    w("")
    w("== Stepped faces: splits proposed (a person applies them)")
    for p in v.objects.proposals:
        kind = "parallel planes (a step)" if p.get("parallel") else "NOT parallel (not a step; other faces?)"
        if p.get("levels_without_plane"):
            kind += "; levels without a plane of their own (1-2 points): " + \
                " / ".join(", ".join(x) for x in p["levels_without_plane"])
        w(f"{p['face']}: {p['status']}; {kind}; follows the names' face numbers: {'yes' if p['follows_face_numbers'] else 'NO'}"
          f"  (face numbers: " + "; ".join(f"{k}: {', '.join(n)}" for k, n in p["face_numbers"].items()) + ")")
        for lv in p["levels"]:
            fl = "—" if lv["flatness_mm"] is None else f"{lv['flatness_mm']:.2f} mm"
            an = "—" if lv["angle_deg"] is None else f"{lv['angle_deg']:.2f}°"
            w(f"    level at {lv['offset_mm']:+8.2f} mm: {', '.join(lv['photo'])}  (own plane: flat to {fl}, angle {an})")
        w("    each point's distance from the plane of the largest level: "
          + ", ".join(f"{n} {d:+.2f}" for n, d in p["distance_mm"].items()))
    if v.problems:
        w("")
        w("== PROBLEMS (what must hold across faces and does not)")
        for x in v.problems:
            w(f"- {x}")
    w("")
    w("== Notices (making the objects)")
    for n in v.notes or ["none"]:
        w(f"- {n}")
    if v.migration:
        w("")
        w("== faces.json migrated")
        for n in v.migration:
            w(f"- {n}")
        for e in v.objects.edits:
            w(f"- edit: {e['op']} {e['target']} → {e['after'].get('faces') if isinstance(e['after'], dict) else e['after']}")
    w("")
    w("== Reference points")
    w(f"from {v.reference_source or '(none)'}")
    if v.references is not None:
        for p in v.references.points:
            world = "world: none (estimated)" if p.world is None else \
                f"world {p.world.xyz} used as {p.world.use}, covariance {'not in the file' if p.world.covariance is None else 'given'}"
            covs = Counter("not in the file" if o.covariance is None else
                           ("0" if not np.any(o.covariance) else "given") for o in p.observations)
            w(f"{p.name}: {len(p.observations)} scans ({', '.join(o.scan for o in p.observations)}); {world}; "
              f"covariance: " + ", ".join(f"{k} ×{n}" for k, n in covs.items()))
        lv = Counter(c.level for c in v.reference_checks)
        w(f"row checks: {lv.get('error', 0)} errors, {lv.get('notice', 0)} notices")
        kinds = Counter(c.text.split(": ", 1)[-1] for c in v.reference_checks)
        for t, n in kinds.most_common():
            w(f"  - {t} ×{n}")
    for n in v.reference_notes:
        w(f"- {n}")
    w("")
    a = v.assignment
    w(f"== Mark faces: {len(v.marks)} Register planes; given to a face by their stickers: {len(a.given)}; "
      f"not given: {len(a.not_given)}")
    for m, why in sorted(a.not_given, key=lambda x: (x[1].split(' ')[0], x[0].scan, x[0].group_id)):
        if m.circles:
            w(f"  {m.scan} {m.group} p{m.plane_index}: {why}")
    nostk = Counter(m.scan for m, why in a.not_given if not m.circles)
    if nostk:
        w(f"  no stickers found on it: {sum(nostk.values())} planes ("
          + ", ".join(f"{s} {n}" for s, n in sorted(nostk.items(), key=lambda x: (len(x[0]), x[0]))) + ")")
    for x in a.warnings:
        w(f"  WARNING {x}")
    w("")
    w("== Solutions")
    for n in v.solution_notes:
        w(f"NOTE {n}")
    if v.solutions:
        for r, stale, checks in v.solutions:
            w(f"{r.id} ({r.created}): {'STALE' if stale else 'up to date'}")
            for c in checks:
                w(f"    {c.input}: {c.status} ({c.then.get('path')} → {c.now.get('path')})")
    else:
        w("no solution record (objects/solutions/ is not there): whether the current solution is stale cannot be told from "
          "input versions.")
        e = v.run_estimate
        if e:
            w(f"  estimate by file times only: registration/transforms.json made {e['transforms_created']};")
            if e["inputs_newer"]:
                for k, (p, t) in e["inputs_newer"].items():
                    w(f"    {k}: {p} changed after it ({t}) — possibly stale")
            else:
                w("    no input file changed after it")
            for k, d in e["versions_now"].items():
                w(f"    input {k}: {d.get('path')} sha256 {str(d.get('sha256'))[:12]}")
    return "\n".join(L) + "\n"
