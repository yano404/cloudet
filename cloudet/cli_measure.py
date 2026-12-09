"""Cli measure."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from cloudet.data.exports import read_export_or_record, write_export
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs
from cloudet.cli_project import (_project_command)


def build_evaluate_faces_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet evaluate-faces",
        description=(
            "Every pair of fitted faces (planes of the Measure groups): the 1σ of "
            "their relative position along the normal, from the saved registration, "
            "split into scan connection, plane fit (face error, not reduced "
            "by the number of points) and the photogrammetry's share. Read only."
        ),
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    p.add_argument("--phase", default="measure", choices=("measure", "register"),
                   help="whose groups are the faces (default: measure)")
    p.add_argument("--limit-um", type=float, default=100.0, help="pairs above this are listed (default 100)")
    p.add_argument("--face-sigma-mm", "--delta-mm", type=float, default=None, help="surface error per face (1σ)")
    p.add_argument("--json", metavar="FILE", default=None, help="write every face and pair to FILE")
    p.add_argument("--top", type=int, default=20, help="pairs listed (worst first; default 20)")
    d = p.add_argument_group("measuring surface error (--estimate-delta)")
    d.add_argument("--estimate-delta", action="store_true",
                   help="measure surface error instead: from faces seen by 2+ scans (their gaps after the registration) and "
                        "from the regions of faces seen by one scan")
    d.add_argument("--max-angle-deg", type=float, default=1.0, help="same face in two scans: normals within (default 1)")
    d.add_argument("--max-gap-mm", type=float, default=2.0, help="same face in two scans: gap within (default 2)")
    d.add_argument("--grid", type=int, default=3, help="regions per side of a face (default 3)")
    return p


def _run_estimate_delta(args) -> int:
    from cloudet.measure.saved_faces import estimate_delta

    try:
        with (capture_reads() if args.json else nullcontext()) as reads:
            est = estimate_delta(args.project_dir, phase=args.phase, max_angle_deg=args.max_angle_deg,
                                 max_gap_mm=args.max_gap_mm, grid=args.grid)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if est.multi_delta_um is None:
        print("faces in 2+ scans: no face matched in another scan")
    else:
        print(f"faces in 2+ scans: {len(est.pairs)} pairs; surface error {est.multi_delta_um:.0f} um (1σ {est.multi_sigma_um:.0f} um)")
        for p in sorted(est.pairs, key=lambda p: -abs(p.gap_um))[: args.top]:
            print(f"  {p.a:28s} {p.b:28s} gap {p.gap_um:+7.0f} um  pose + noise {p.v0_um:5.0f} um")
    one = [r for r in est.regions if r.single_scan]
    single = "none" if est.single_delta_um is None else f"{est.single_delta_um:.0f} um"
    every = "none" if est.all_regions_delta_um is None else f"{est.all_regions_delta_um:.0f} um"
    print(f"faces in one scan: {len(one)} faces, {args.grid}×{args.grid} regions; surface error {single} "
          f"(every face's regions: {every})")
    for r in sorted(one, key=lambda r: -r.delta_um)[: args.top]:
        print(f"  {r.face:28s} {r.n_regions} regions  scatter {r.scatter_um:5.0f} um  noise {r.noise_um:4.0f} um  "
              f"surface error {r.delta_um:5.0f} um")
    for n in est.notes:
        print(f"  note: {n}")
    if args.json:
        write_export(args.json, "face_surface_error", est.to_json(), inputs=record_inputs(args.project_dir, reads))
        print(f"wrote {args.json}")
    return 0


def _run_evaluate_faces(argv: list[str]) -> int:
    from cloudet.measure.saved_faces import evaluate_faces

    args = build_evaluate_faces_parser().parse_args(argv)
    if args.estimate_delta:
        return _run_estimate_delta(args)
    try:
        with (capture_reads() if args.json else nullcontext()) as reads:
            res = evaluate_faces(args.project_dir, phase=args.phase, limit_um=args.limit_um,
                                 face_sigma_mm=args.face_sigma_mm)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    over = res.over_limit()
    print(f"{len(res.planes)} faces ({args.phase}), {len(res.pairs)} pairs; surface error {res.face_sigma_mm:g} mm; "
          f"photogrammetry {'split out' if res.photogrammetry else 'not used'}; "
          f"{len(over)} pair(s) above {res.limit_um:g} um")
    print(f"  {'face A':28s} {'face B':28s} {'1σ um':>7s} {'scans':>7s} {'fit':>6s} {'photo':>6s}  dominant")
    for p in sorted(res.pairs, key=lambda p: -p.sigma_um)[: args.top]:
        photo = "" if p.photo_um is None else f"{p.photo_um:6.0f}"
        print(f"  {p.a:28s} {p.b:28s} {p.sigma_um:7.0f} {p.pose_um:7.0f} {p.fit_um:6.0f} {photo:>6s}  {p.dominant}")
    for n in res.notes:
        print(f"  note: {n}")
    if args.json:
        write_export(args.json, "face_evaluation", res.to_json(), inputs=record_inputs(args.project_dir, reads))
        print(f"wrote {args.json}")
    return 0


def build_reduce_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet reduce",
        description=(
            "Constructive geometry reduction: bind scanned faces from a saved "
            "project, apply offset / intersection steps from a recipe, and "
            "write analysis parameters to geometry.json. If the recipe has "
            "frame metadata, survey coordinates stay at the top level and an "
            "aligned copy is added."
        ),
    )
    p.add_argument("project_dir", help="project directory: a single-scan project (groups/) or a multi-scan "
                                       "project's root (faces naming scans)")
    p.add_argument(
        "--recipe",
        metavar="FILE",
        help="reduction recipe JSON (faces + construct + export; optional frame). Faces naming a scan "
             '("scan": id, or "scans": [...] for one face seen by several) run across the scans in the '
             "registered frame, with a 1σ per result",
    )
    p.add_argument("--objects", action="store_true",
                   help="resolve recipe faces from the saved object face IDs")
    p.add_argument("--phase", choices=("measure", "register"), default="measure",
                   help="multi-scan: whose groups the faces are read from (default: measure)")
    p.add_argument("--max-tilt-regions", type=int, default=9, metavar="N",
                   help="multi-scan: at most N regions of a face count as independent for its tilt error "
                        "(default 9, as 3 × 3)")
    p.add_argument("--suggest-faces", action="store_true",
                   help="multi-scan: list faces of two scans that look like one face, as recipe snippets "
                        "(nothing is merged)")
    p.add_argument("--check", metavar="GEOMETRY",
                   help="multi-scan: say whether a geometry.json is still up to date with the project "
                        "(registration, groups used); exit 1 when not")
    p.add_argument(
        "-o",
        "--output",
        default="geometry.json",
        metavar="FILE",
        help="output path (default: ./geometry.json)",
    )
    return p


def _run_reduce(argv: list[str]) -> int:
    parser = build_reduce_parser()
    args = parser.parse_args(argv)
    project = Path(args.project_dir)
    writes = not (args.check or args.suggest_faces) and Path(args.output).resolve().is_relative_to(project.resolve())
    return _project_command(project, writes=writes, run=lambda: _reduce_command(args, project, parser))


def _reduce_command(args, project, parser) -> int:
    from cloudet.measure.reduction_session import (
        geometry_summary_path,
        load_recipe,
        run_reduction,
        write_geometry_json,
        write_geometry_summary_json,
    )

    if args.check or args.suggest_faces:
        return _run_reduce_multiscan_info(project, args)
    if not args.recipe:
        parser.print_usage(sys.stderr)
        print("error: --recipe is required (unless --check or --suggest-faces)", file=sys.stderr)
        return 2
    try:
        recipe = load_recipe(args.recipe)
        from cloudet.measure.multiscan import run_multiscan_reduction, scan_face_specs

        if args.objects:
            from cloudet.measure.object_inputs import load_reduction_inputs
            from cloudet.measure.multiscan import reduce_observations

            inputs = load_reduction_inputs(project, recipe)
            result = reduce_observations(recipe, inputs, max_tilt_regions=args.max_tilt_regions)
        elif scan_face_specs(recipe) is not None:
            result = run_multiscan_reduction(project, recipe, phase=args.phase, max_tilt_regions=args.max_tilt_regions)
        else:
            result = run_reduction(project, recipe)
        out = write_geometry_json(args.output, result, project_record=False)
        summary_out = write_geometry_summary_json(
            geometry_summary_path(out), result, project_record=False
        )
    except (OSError, ValueError, KeyError, TypeError, NotADirectoryError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    n_p = len(result.planes)
    n_l = len(result.lines)
    n_x = len(result.points)
    frame_note = ", survey + aligned" if result.aligned else ", frame: survey"
    print(
        f"wrote {out}  ({n_p} plane(s), {n_l} line(s), {n_x} point(s); "
        f"export={result.exported}{frame_note})"
    )
    print(f"wrote {summary_out}  (slim names + coordinates)")
    if result.uncertainty:
        _print_reduce_sigma(result)
    return 0


def _print_reduce_sigma(result) -> None:
    """The 1σ of every result across scans and its parts (µm, or millidegrees for angles)."""
    u = result.uncertainty
    print(f"1σ (registration of {u['registration'].get('created')}; face error (1σ) = {u.get('face_sigma_mm', u.get('delta_mm', 0.0)) * 1e3:.0f} µm"
          f"{'; with photogrammetry' if u['photogrammetry'] else ''}):")
    print(f"  {'':12} {'kind':8} {'total':>9} {'connection':>11} {'fit':>9} {'photo':>9}  (µm; angles: mdeg)")
    rows = [(eid, kind, rec.get("sigma") or {}) for kind, recs in (("plane", result.planes), ("line", result.lines),
                                                                   ("point", result.points)) for eid, rec in recs.items()]
    rows += [(str(m["id"]), str(m["op"]), m.get("sigma") or {}) for m in result.measures or []]
    for eid, kind, sig in rows:
        unit = "deg" if "total_deg" in sig else "mm"
        scale = 1e3  # µm, or millidegrees

        def f(part):
            v = sig.get(f"{part}_{unit}")
            return f"{v * scale:9.1f}" if v is not None else f"{'—':>9}"

        line = f"  {eid:12} {kind[:8]:8} {f('total')} {f('connection'):>11} {f('fit')} {f('photogrammetry')}"
        print(line + (f"  ({sig['note']})" if sig.get("note") else ""))
    for w in u.get("warnings", []):
        print(f"  warning: {w}")
    for n in u.get("notes", []):
        print(f"  note: {n}")


def _run_reduce_multiscan_info(project: Path, args) -> int:
    import json as _json

    from cloudet.data.formats import GEOMETRY
    from cloudet.measure.multiscan import reduction_registration_stale, suggest_face_merges

    try:
        if args.check:
            doc = _json.loads(Path(args.check).read_text(encoding="utf-8"))
            if "format" in doc:
                doc = read_export_or_record(args.check, "geometry", GEOMETRY)
            why = reduction_registration_stale(doc, project)
            if why:
                print(f"{args.check}: {why}")
                return 1
            print(f"{args.check}: up to date with {project}")
            return 0
        got = suggest_face_merges(project, args.phase)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not got:
        print("no faces of two scans look like one face")
        return 0
    print(f"{len(got)} pair(s) of faces that look like one face (merge them in the recipe if they are):")
    for s in got:
        print(f"  {s['faces'][0]}  +  {s['faces'][1]}  (gap {s['gap_mm'] * 1e3:.0f} µm)")
        print(f"    {_json.dumps(s['spec'])}")
    return 0


def _run_objects(argv) -> int:
    """``cloudet objects PROJECT [--photogrammetry CSV]``: the project's objects › faces › sources, the
    reference points, the Mark faces not given to a face, and whether the runs are stale (read only)."""
    import argparse

    from cloudet.register.object_inputs_view import project_view
    from cloudet.measure.object_report import format_view

    ap = argparse.ArgumentParser(prog="cloudet objects", description=_run_objects.__doc__)
    ap.add_argument("project")
    ap.add_argument("--photogrammetry", metavar="CSV", default=None,
                    help="make the objects from this table instead of registration/photogrammetry.json")
    args = ap.parse_args(argv)
    try:
        v = project_view(args.project, photo_csv=args.photogrammetry)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(format_view(v))
    return 0
