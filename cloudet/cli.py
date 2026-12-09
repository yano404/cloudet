"""Command line interface.

Primary entry (GUI-first)::

    cloudet [project_dir] [--cloud <file>]
    cloudet register <project> [--force] [--adjust-only] [--no-cones|--no-stickers|--no-edges|--no-photogrammetry] [--leave-out-undetermined] [--reference SCAN|photogrammetry] [--exclude-edge SCAN-SCAN …] [--check] [--restore-previous] [--[no-]hold-sticker-normal] …
    cloudet edge-exclusions <project> list | add SCAN-SCAN --reason TEXT [--date D] | remove SCAN-SCAN
    cloudet photogrammetry <project> import <csv> [--units m] | match [--pair STICKER=POINT …] | compare-centres [--json FILE]
    cloudet evaluate-faces <project> [--phase measure] [--limit-um 100] [--json FILE]
    cloudet reduce <project> --recipe recipe.json [-o geometry.json]
    cloudet migrate <project> [--recipe FILE] [--geometry FILE] [--dry-run]
    cloudet convert <input> [<input> ...] [-o OUT] [--force]
    cloudet cache <project> [--scan ID ...] [--force]
    cloudet version

Interactive pick / Fit / residual QC / save all live in the app.
``register`` computes the ICP edges and the joint adjustment of a multi-scan
project (settings: ``registration`` in settings.json).
``reduce`` derives analysis geometry from saved fits + a recipe.
``migrate`` rewrites legacy recipe / geometry / group JSON keys in place.
``convert`` turns text point clouds (x,y,z per line) into double-precision PLY.
``cache`` prepares the display points and pick index of every scan of a
multi-scan project, so the first switch to a scan in the app only loads them.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import cloudet
from cloudet.data.registration_files import transforms_path
from cloudet.core.se3 import transform_rows
from cloudet.data.formats import TRANSFORMS, load_payload
from cloudet.data.exports import read_export_or_record, write_export
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs


def build_app_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet",
        description=(
            "Detector survey tool: open a project and extract planar faces "
            "from a point cloud (pick, fit, residual QC, save)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  cloudet --cloud scan.ply\n"
            "  cloudet ~/surveys/run1 --cloud scan.ply\n"
            "  cloudet register ~/surveys/run1\n"
            "  cloudet reduce ~/surveys/run1 --recipe recipe.json -o geometry.json\n"
            "  cloudet migrate ~/surveys/run1 --dry-run\n"
            "  cloudet convert scan_1.txt scan_2.txt -o ply/\n"
            "  cloudet version\n"
        ),
    )
    p.add_argument(
        "project_dir",
        nargs="?",
        default="cloudet_result",
        help="project directory (created if missing; default: ./cloudet_result; "
             "also choosable in the app)",
    )
    p.add_argument(
        "--cloud",
        "--pcd",
        dest="cloud",
        default=None,
        metavar="FILE",
        help="point cloud to load at startup: opened as a scan of the project (added if new; not in an "
             "older single-scan project's folder, which is not read) (--pcd is an alias)",
    )
    return p


def build_register_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet register",
        description=(
            "Register the scans of a multi-scan project: ICP between every "
            "overlapping pair (cached in registration/edges/), then the joint "
            "adjustment with the markers. Writes registration/transforms.json "
            "and covariance.npz. Settings: 'registration' in settings.json."
        ),
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    p.add_argument("--force", action="store_true", help="recompute every ICP edge")
    p.add_argument(
        "--adjust-only",
        action="store_true",
        help="adjust with the cached edges (no ICP)",
    )
    p.add_argument(
        "--report",
        metavar="FILE",
        default=None,
        help=("write a report of the saved registration to FILE (text) and FILE with .json. "
              "Alone it computes nothing (it says so, and warns when the saved ICP edges no longer "
              "match the clouds or the ICP settings); with --adjust-only / --force it reports after them"),
    )
    k = p.add_argument_group(
        "kinds of observation",
        "leave a kind out of this run (settings.json unchanged; recorded in transforms.json)",
    )
    for kind, what in (("cones", "the cones (and other non-sticker markers)"), ("stickers", "the stickers"),
                       ("edges", "the ICP edges"), ("photogrammetry", "the photogrammetry points")):
        k.add_argument(f"--no-{kind}", action="store_true", help=f"adjust without {what}")
    k.add_argument("--exclude-photogrammetry", metavar="GROUPS", default=None,
                   help="leave these detectors' photogrammetry points out of this run, comma-separated (e.g. ZBOX,ZFR: "
                        "the names' heads less the face letter); '' uses them all. Recorded in transforms.json")
    k.add_argument("--exclude-edge", metavar="SCAN-SCAN", action="append", default=[],
                   help="leave this ICP overlap out of this run only (e.g. scan_13-scan_12; repeat for more). The "
                        "overlaps recorded as left out (cloudet edge-exclusions) are left out anyway. Recorded in "
                        "transforms.json")
    k.add_argument("--leave-out-undetermined", action="store_true",
                   help="when the kinds used leave some scans undetermined, adjust without them "
                        "(they get no transform); otherwise they are listed and nothing is written")
    p.add_argument("--reference", metavar="SCAN|photogrammetry", default=None,
                   help="the reference for this run: a scan (held fixed) or 'photogrammetry' (no scan fixed; the "
                        "photogrammetry frame, its scale held). Default: the setting ('reference'; scans.json's "
                        "fixed scan when empty). Recorded in transforms.json")
    p.add_argument("--check", action="store_true",
                   help="the leave-one-out test, exactly: adjust the registration in use again without each "
                        "photogrammetry point and marker observation (variance components estimated again) and "
                        "list the suspect ones (registration/leave_one_out.json; a minute or two). After an "
                        "adjustment the quick test (every weight kept) is listed anyway")
    p.add_argument("--restore-previous", action="store_true",
                   help="swap the adjustment in use and the one before the last Adjust (registration/previous/); "
                        "nothing is computed")
    g = p.add_argument_group(
        "sticker noise",
        "override the settings for this run (recorded in transforms.json, settings.json unchanged)",
    )
    for part, where in (("normal", "along the face normal"), ("tangent", "in the face")):
        g.add_argument(
            f"--hold-sticker-{part}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"variance components leave the sticker noise {where} as given (or estimate it)",
        )
        g.add_argument(
            f"--sticker-sigma-{part}",
            type=float,
            metavar="MM",
            default=None,
            help=f"a-priori sticker noise {where} (mm)",
        )
    return p


def build_photogrammetry_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet photogrammetry",
        description=(
            "Photogrammetry points of the stickers: import them into "
            "registration/photogrammetry.json, and match them to the registered "
            "stickers (registration/photogrammetry_matches.json). cloudet register "
            "then adjusts with them."
        ),
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    sub = p.add_subparsers(dest="action", required=True)
    imp = sub.add_parser("import", help="read a CSV / TSV (name, x, y, z[, sigma_mm | sx, sy, sz][, use][, note])")
    imp.add_argument("file", help="CSV / TSV file")
    imp.add_argument("--units", default=None, help="units of its coordinates (default: settings photogrammetry_units)")
    m = sub.add_parser("match", help="match the points to the stickers of the last registration")
    m.add_argument("--pair", nargs="+", metavar="STICKER=POINT", default=None,
                   help="3 or more pairs given by hand; the rest is matched from them (default: automatic)")
    cc = sub.add_parser("compare-centres", help="the rim fit's and Detect's sticker centres against the matched "
                                                "photogrammetry points (normal / in the face); read only")
    cc.add_argument("--json", metavar="FILE", default=None, help="also write every residual to FILE")
    return p


def _run_photogrammetry(argv: list[str]) -> int:
    args = build_photogrammetry_parser().parse_args(argv)
    project = Path(args.project_dir)
    writes = args.action != "compare-centres" or bool(args.json and Path(args.json).resolve().is_relative_to(project.resolve()))
    return _project_command(project, writes=writes, run=lambda: _photogrammetry_command(args, project))


def _photogrammetry_command(args, project) -> int:
    from cloudet.data.store import load_settings
    from cloudet.data.photogrammetry import (
        PhotoSet,
        load_photogrammetry,
        photogrammetry_path,
        read_photogrammetry_csv,
        save_photogrammetry,
    )
    from cloudet.register.photo_matching import match_project

    params = load_settings(project).registration
    try:
        if args.action == "import":
            units = args.units or params.photogrammetry_units
            with capture_reads() as records:
                points = read_photogrammetry_csv(args.file, units=units)
            old = load_photogrammetry(project)
            path = save_photogrammetry(project, PhotoSet(points), inputs=record_inputs(project, records))
            from cloudet.data.photogrammetry import describe_photogrammetry

            lines = describe_photogrammetry(points, units=units, default_sigma_mm=params.photogrammetry_sigma_mm)
            print(f"read {lines[0]} into {path}" + (f" (replaced {len(old.points)})" if old is not None else ""))
            for line in lines[1:]:
                print(f"  {line}")
            if (project / "registration" / "photogrammetry_matches.json").is_file():
                print("note: match again: pairs of points that changed stop the adjustment until then")
            return 0
        if args.action == "compare-centres":
            from cloudet.register.centres import compare_centres, format_comparison

            with (capture_reads() if args.json else nullcontext()) as reads:
                res = compare_centres(project, params)
            print(format_comparison(res), end="")
            if args.json:
                write_export(args.json, "sticker_centres", res.to_json(), inputs=record_inputs(project, reads))
                print(f"wrote {args.json}")
            return 0
        pairs = None
        if args.pair:
            pairs = []
            for item in args.pair:
                if "=" not in item:
                    raise ValueError(f"{item!r}: give STICKER=POINT")
                m, pt = item.split("=", 1)
                pairs.append((m.strip(), pt.strip()))
        res = match_project(project, params, pairs=pairs)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    S = res.similarity
    print(f"{len(res.used_pairs())} matched (RMS {res.rms_mm * 1e3:.0f} um, max {res.max_mm * 1e3:.0f} um); "
          f"scale {S.scale:.6f}; {len(res.unmatched_photo)} points and {len(res.unmatched_markers)} stickers not matched")
    for w in res.warnings:
        print(f"  warning: {w}")
    print(f"wrote {photogrammetry_path(project).with_name('photogrammetry_matches.json')}")
    return 0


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


def build_migrate_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet migrate",
        description=(
            "Rewrite legacy on-disk JSON to the current schema: recipe operand "
            "keys (v2), plane records (normal+d), and entity parents. Always "
            "scans <project>/groups/group_*.json; optionally migrates recipe "
            "and geometry files. A multi-scan project (scans.json) also migrates "
            "every scan folder (scans/<id>/, measure/<id>/) and "
            "registration/markers.json of version 1 or 2 (its stickers have no "
            "silver-dot point: kept as not used until a sticker export)."
        ),
    )
    p.add_argument("project_dir", help="project directory containing groups/")
    p.add_argument(
        "--recipe",
        default=None,
        metavar="FILE",
        help="recipe JSON to migrate (default: geometry_recipe.json / recipe.json under project if present)",
    )
    p.add_argument(
        "--geometry",
        default=None,
        metavar="FILE",
        help="geometry.json to migrate (default: geometry.json under project if present)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="report files that would change without writing",
    )
    return p


def build_convert_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet convert",
        description=(
            "Convert text point clouds (x,y,z per line; comma, tab, semicolon "
            "or whitespace separated) to double-precision binary PLY. Input is "
            "streamed, so file size is not limited by memory. Existing outputs "
            "are skipped unless --force is given."
        ),
    )
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="text point cloud file(s)")
    p.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "output file (single input, ending in .ply) or output directory "
            "(created if missing; default: next to each input, with a .ply suffix)"
        ),
    )
    p.add_argument(
        "--delimiter",
        choices=("auto", "comma", "semicolon", "tab", "space"),
        default="auto",
        help="column separator (default: auto-detect from the first data line)",
    )
    p.add_argument(
        "--chunk-rows",
        type=int,
        default=4_000_000,
        metavar="N",
        help="rows parsed per chunk (default: 4000000)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing output files",
    )
    return p


def _run_app(args: argparse.Namespace) -> int:
    try:
        from cloudet.app2.window import run
    except ImportError as e:
        print(
            f"error: the Qt UI requires PySide6 + pyvista + pyvistaqt ({e})\n"
            'install with: pip install -e .',
            file=sys.stderr,
        )
        return 1
    return run(args.project_dir, cloud_path=args.cloud)


def _project_command(project: Path, *, writes: bool, run) -> int:
    """Take editing rights before a command changes project records."""
    from cloudet.data.presence import project_cli_writer

    try:
        with project_cli_writer(project, enabled=writes):
            return run()
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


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


def _display_points(root: Path, scans) -> dict:
    """The scans' display points as the GUI holds them (registered; capped as overlays), from their caches."""
    import numpy as np

    from cloudet.data.store import load_settings
    from cloudet.data.scan_projects import scan_display_xyz
    from cloudet.data.pose_files import load_pose_covariance
    from cloudet.data.scans import load_scans

    v = load_settings(root).view
    T = load_pose_covariance(root).transforms
    by_id = {s.id: s for s in load_scans(root).scans}
    out = {}
    for sid in scans:
        if sid not in T or sid not in by_id:
            continue
        xyz = scan_display_xyz(root, by_id[sid], voxel_size=v.display_voxel_size_mm, max_points=v.display_max_points,
                               backend=v.display_downsample_backend)
        if len(xyz) > v.overlay_max_points:
            xyz = xyz[np.sort(np.random.default_rng(0).choice(len(xyz), size=v.overlay_max_points, replace=False))]
        out[sid] = transform_rows(T[sid], xyz)
    return out


def _run_face_gap(argv: list[str]) -> int:
    """A picked face and the shown scans' surfaces against it, as Register's Review dock shows them."""
    import time

    import numpy as np

    from cloudet.register.face_gap import (
        CUBE_MM,
        MAX_CUBE_MM,
        SECTION_BAND_MM,
        SMOOTH_MM,
        CropCache,
        datum_words,
        default_colour,
        face_gap_project,
        save_pictures,
    )

    p = argparse.ArgumentParser(
        prog="cloudet face-gap",
        description="Mark's pick on scan S's source points at a place of the registered frame (not saved); every "
                    "scan's points on the face (S's too) and their heights from its plane (µm; + = nearer the camera); "
                    "per other scan, the median of its gaps to S in the same 5 mm bins, spread, tilt and predicted 1σ; "
                    "pictures (the points with heights × k, the projection with the section's band and every scan's "
                    "points near the section's line) and json. Reads only.")
    p.add_argument("project_dir")
    p.add_argument("--scan", required=True, help="S: the scan picked")
    p.add_argument("--at", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="the pick (registered, mm)")
    p.add_argument("--view-dir", nargs=3, type=float, required=True, metavar=("DX", "DY", "DZ"),
                   help="the camera's viewing direction (camera → scene)")
    p.add_argument("--view-up", nargs=3, type=float, default=[0.0, 0.0, 1.0], metavar=("UX", "UY", "UZ"))
    p.add_argument("--scans", required=True, help="the other shown scans, comma-separated")
    p.add_argument("--row", type=float, metavar="V_MM", help="the section along u at v = V_MM (default: through the pick)")
    p.add_argument("--col", type=float, metavar="U_MM", help="the section along v at u = U_MM instead")
    p.add_argument("--band", type=float, default=SECTION_BAND_MM,
                   help=f"the section's points: within this of its line (mm, default {SECTION_BAND_MM:g})")
    p.add_argument("--smooth", type=float, default=SMOOTH_MM,
                   help=f"window of the section's moving median (mm, default {SMOOTH_MM:g})")
    p.add_argument("--k", type=int, default=100, help="height magnification of the zoomed picture (default 100)")
    p.add_argument("--cube", type=float, default=CUBE_MM, help=f"side of the cube read around the pick (mm, default {CUBE_MM:g})")
    p.add_argument("--screen", action="store_true",
                   help="as the GUI: read only the scans whose display points lie on the face. WRITES to the project "
                        "where they are missing: a scan's display cache (its cloud read whole) and the clouds' hash "
                        "memo (scans/<id>/cache/). Not for a project that must stay untouched")
    p.add_argument("--no-blocks", action="store_true", help="read the whole clouds even where a block cache exists")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    try:
        from cloudet.data.scans import load_scans

        with capture_reads() as reads:
            ids = [s.id for s in load_scans(Path(args.project_dir)).scans]
            cache = CropCache(use_blocks=not args.no_blocks, read_only=True)  # reads only: not even a hash memo
            display = None
            if args.screen:
                display = _display_points(Path(args.project_dir), scans)
            t0 = time.perf_counter()
            face, gaps, info = face_gap_project(args.project_dir, args.scan, args.at, args.view_dir, args.view_up, scans,
                                                cache=cache, cube_mm=args.cube, display=display,
                                                max_cube_mm=max(args.cube, MAX_CUBE_MM) if args.cube == CUBE_MM else args.cube)
        dt = time.perf_counter() - t0
        colours = {s: default_colour(s, ids) for s in gaps}
        along, at = ("v", args.col) if args.col is not None else ("u", args.row)
        files = save_pictures(face, gaps.values(), args.out, colours=colours, along=along, at_mm=at, band_mm=args.band,
                              smooth_mm=args.smooth, k=args.k, inputs=record_inputs(args.project_dir, reads),
                              stem=f"face_{args.scan}_{'_'.join(s for s, g in gaps.items() if s != args.scan and 'median_um' in g.summary)}")
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"the face (seed: {face.scan}'s pick, {face.n_points:,} points, mad {face.mad_um:.0f} µm): "
          f"{len(face.bins_i):,} bins; {datum_words(face)}; n {np.round(face.n, 3).tolist()}"
          + ("  (the seed's pick goes beyond the range read)" if face.beyond else ""))
    print("each scan: d = its height minus the median of the other scans' in each bin")
    for s, g in gaps.items():
        m = g.summary
        if "median_um" in m:
            print(f"  {s}: median {m['median_um']:+.0f} µm {m['words']}, {m['n_bins']} bins, spread {m['spread_um']:.0f} µm, "
                  f"tilt {m.get('tilt_urad', float('nan')):.0f} µrad, predicted 1σ {m.get('sigma_um', float('nan')):.0f} "
                  f"(with surface error {m.get('sigma_with_surface_um', float('nan')):.0f}) µm, {m.get('times_sigma', float('nan')):.1f}σ; "
                  f"{m['points']} points" + ("  few bins" if m["few_bins"] else ""))
            for t, q in m.get("pairs", {}).items():
                print(f"      vs {t}: {q['median_um']:+.0f} µm in {q['n_bins']} common bins, 1σ "
                      f"{q.get('sigma_with_surface_um', float('nan')):.0f} µm (with surface error)")
        else:
            print(f"  {s}: {m.get('note', '')}")
    for s, why in info["skipped"].items():
        print(f"  {s}: left out ({why})")
    picks = info.get("regions", {})
    if len(face.owners) > 1:
        print(f"range: the union of the picks of {', '.join(picks)} ({len(face.bins_i):,} bins)")
    for s, r in picks.items():
        if r:
            print(f"  {s}'s pick: {r['bins']:,} bins, {r['points']:,} points, mad {r['mad_um']:.0f} µm")
    for s, why in info.get("refused", {}).items():
        print(f"  {s}'s pick not used: {why}")
    print(f"{dt:.1f} s; read " + ", ".join(f"{k} ({v})" for k, v in info["read"].items())
          + ("; not read (display points on the face: " + ", ".join(f"{k} {n}" for k, n in info["screen"].items()
                                                                     if k not in info["read"]) + ")"
             if any(k not in info["read"] for k in info["screen"]) else "")
          + f"; {info['crop_points']:,} points held ({info['crop_bytes'] / 1e6:.0f} MB)")
    print("  " + ", ".join(f"{k} {v:.1f} s" for k, v in info["seconds"].items()))
    for f in files:
        print(f"wrote {f}")
    return 0


def _run_faces(argv: list[str]) -> int:
    """Named faces of a multi-scan project (measure/faces.json): Mark's (or Measure's) planes by name."""

    from cloudet.measure import named_faces as nf

    p = argparse.ArgumentParser(prog="cloudet faces",
                                description="Name the planes that are one face (measure/faces.json), list and check "
                                            "them, compare their planes, make the Reduce recipe of the names.")
    p.add_argument("project_dir")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="names, their planes (status, quality) and their planes' differences")
    for name in ("add", "remove"):
        q = sub.add_parser(name, help=f"{name} a plane to/from a name")
        q.add_argument("name")
        q.add_argument("scan")
        q.add_argument("group")
        q.add_argument("--phase", choices=nf.PHASES, default="register", help="Mark's planes: register (default)")
        q.add_argument("--plane", type=int, default=0, help="plane index (default 0)")
    q = sub.add_parser("rename")
    q.add_argument("old")
    q.add_argument("new")
    q = sub.add_parser("recipe", help="the version-3 Reduce recipe of the names")
    q.add_argument("--names", nargs="*")
    q.add_argument("-o", "--output", required=True)
    q = sub.add_parser("relation", help="distance and angle of two names with 1σ")
    q.add_argument("a")
    q.add_argument("b")
    q = sub.add_parser("suggest", help="planes of two scans that look like one face (nothing is named)")
    q.add_argument("--phase", choices=nf.PHASES + ("both",), default="both")
    q.add_argument("--no-overlap", action="store_true",
                   help="also one plane seen where the scans do not overlap (angle 0.5°, 1 mm)")
    args = p.parse_args(argv)
    root = Path(args.project_dir)
    try:
        with (capture_reads() if args.cmd == "recipe" else nullcontext()) as reads:
            faces = nf.load_faces(root)
        if args.cmd in ("add", "remove", "list"):
            planes = nf.current_planes(root)
        if args.cmd == "add":
            nf.save_faces(root, faces.with_member(args.name, nf.member_for(planes, args.scan, args.phase, args.group,
                                                                            args.plane)))
        elif args.cmd == "remove":
            nf.save_faces(root, faces.without_member(args.name, (args.scan, args.phase, args.group, args.plane)))
        elif args.cmd == "rename":
            nf.save_faces(root, faces.renamed(args.old, args.new))
        elif args.cmd == "recipe":
            out = Path(args.output)
            write_export(out, "face_recipe", nf.recipe_from_faces(faces, args.names), inputs=record_inputs(root, reads))
            print(f"wrote {out}")
        elif args.cmd == "list":
            checks = nf.check_faces(faces, planes)
            for name in faces.names():
                print(name)
                for c in checks[name]:
                    q = c.quality or {}
                    frac = q.get("inlier_fraction")
                    print(f"  {c.member.label:36} {c.status:8}"
                          + (f" {q['n_points']:>8,} pts  inliers {frac * 100:3.0f}%" if frac is not None else
                             (f" {q['n_points']:>8,} pts" if q else ""))
                          + (f"  mad {q['mad_um']:.0f} µm {q['status']}" if q else ""))
                for r in nf.compare_members(root, faces, name, planes):
                    flag = "  <-- over 3" if abs(r["ratio"]) > 3 else ""
                    print(f"    {r['a']} → {r['b']}: {r['diff_um']:+.0f} µm, {r['angle_deg']:.3f}°, σ {r['sigma_um']:.0f} µm, "
                          f"ratio {r['ratio']:+.2f}{flag}")
        elif args.cmd == "relation":
            from cloudet.measure.multiscan import face_relation

            r = face_relation(root, nf.recipe_from_faces(faces, [args.a, args.b]), args.a, args.b)
            def fmt(v, unit):
                return "—" if v is None else f"{v:.1f} {unit}"
            print(f"distance {args.b} from {args.a}: {r['distance_um']:.0f} µm, 1σ {fmt(r['distance_sigma_total_um'], 'µm')} "
                  f"(connection {fmt(r['distance_sigma_connection_um'], 'µm')}, fit {fmt(r['distance_sigma_fit_um'], 'µm')}, "
                  f"photogrammetry {fmt(r['distance_sigma_photogrammetry_um'], 'µm')})")
            print(f"angle {r['angle_deg']:.4f}°, 1σ {fmt(r['angle_sigma_total_deg'] and r['angle_sigma_total_deg'] * 1e3, 'mdeg')}")
            for w in r["warnings"]:
                print(f"  warning: {w}")
        elif args.cmd == "suggest":
            from cloudet.measure.multiscan import suggest_face_merges

            phases = nf.PHASES if args.phase == "both" else (args.phase,)
            kw = dict(require_overlap=False, max_angle_deg=0.5, max_gap_mm=1.0) if args.no_overlap else {}
            got = suggest_face_merges(root, phases=phases, **kw)
            print(f"{len(got)} candidate(s) (nothing is named: add the ones that are one face)")
            for s in got:
                print(f"  {s['faces'][0]} + {s['faces'][1]}: {s['angle_deg']:.3f}°, {s['gap_mm'] * 1e3:+.0f} µm, "
                      f"{s['centre_distance_mm']:.0f} mm apart, overlap {s['overlap'] * 100:.0f}%, ratio {s['ratio']:+.2f}")
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _run_check_overlap(argv: list[str]) -> int:
    """Surface differences where two registered scans overlap (read only)."""

    from cloudet.register.overlap_analysis import check_overlap, write_overlap

    p = argparse.ArgumentParser(
        prog="cloudet check-overlap",
        description="Where two registered scans overlap: their surfaces' differences per block_mm cube (µm) "
                    "against the predicted 1σ from the pose covariance, the tilt between them, and the ratio. "
                    "Reads the clouds, transforms.json and covariance.npz; writes only into --out.")
    p.add_argument("project_dir")
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="a pair of scan ids")
    p.add_argument("--all-edges", action="store_true", help="every saved ICP edge (accepted or not)")
    p.add_argument("--out", required=True, metavar="DIR", help="json and csv per pair, summary.md")
    args = p.parse_args(argv)
    root = Path(args.project_dir)
    pairs = [tuple(x) for x in args.pair]
    edge_info = {}
    try:
        with capture_reads() as reads:
            reg = load_payload(transforms_path(root), TRANSFORMS)
            for e in reg.get("edges") or []:
                edge_info[(e["source"], e["target"])] = e
            if args.all_edges:
                from cloudet.register.run import load_edges
                from cloudet.data.scans import load_scans

                edges = load_edges(root, load_scans(root))
                if edges is None or not edges.records:
                    print("no ICP edges are saved")
                else:
                    pairs += [p_ for p_ in edges.records if p_ not in pairs]
            if not pairs:
                print("nothing to check: give --pair A B or --all-edges")
                return 0 if args.all_edges else 2
            clouds: dict = {}
            results = []
            for a, b in pairs:
                r = check_overlap(root, a, b, clouds=clouds)
                e = edge_info.get((a, b)) or edge_info.get((b, a))
                if e:
                    r.summary["edge"] = {k: e[k] for k in ("used", "reason", "chi2", "dof") if k in e}
                results.append(r)
                for s in [s for s in clouds if s not in {x for pr in pairs[len(results):] for x in pr}]:
                    del clouds[s]  # keep only the clouds still needed
        write_overlap(results, args.out, inputs=record_inputs(root, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print((Path(args.out) / "summary.md").read_text(encoding="utf-8"))
    return 0


def _run_register(argv: list[str]) -> int:
    args = build_register_parser().parse_args(argv)
    project = Path(args.project_dir)
    report_only = args.report and not (args.adjust_only or args.force or args.check or args.restore_previous)
    writes = not report_only or Path(args.report).resolve().is_relative_to(project.resolve())
    return _project_command(project, writes=writes, run=lambda: _register_command(args, project))


def _register_command(args, project) -> int:
    import numpy as np

    from cloudet.data.store import load_settings
    from cloudet.register.run import (
        UndeterminedScans,
        adjust_project,
        compute_edges,
        kinds_text,
        observation_kinds,
    )
    from cloudet.data.registration_files import transforms_path

    from dataclasses import replace

    if args.restore_previous:
        from cloudet.register.run import restore_previous

        others = [f for f, v in (("--force", args.force), ("--adjust-only", args.adjust_only), ("--report", args.report),
                                 ("--leave-out-undetermined", args.leave_out_undetermined),
                                 ("--reference", args.reference), ("--check", args.check),
                                 ("--exclude-edge", args.exclude_edge),
                                 *((f"--no-{k}", getattr(args, f"no_{k}")) for k in ("cones", "stickers", "edges",
                                                                                     "photogrammetry"))) if v]
        if others:
            print(f"error: --restore-previous computes nothing; it does not take {', '.join(others)}", file=sys.stderr)
            return 1

        try:
            doc = restore_previous(project)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"restored the adjustment of {doc.get('created', '?')} "
              f"({kinds_text(doc)}); the one replaced is kept as previous")
        return 0
    if args.exclude_edge and not (args.adjust_only or args.force):
        print("error: --exclude-edge is for an adjustment (with --adjust-only or --force); Check and --report "
              "follow the adjustment in use", file=sys.stderr)
        return 1
    if args.check and not (args.adjust_only or args.force):
        return _run_check(project)
    try:
        exclude_edges = _edge_exclusions_for_run(project, args.exclude_edge)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    params = load_settings(project).registration
    overrides = {
        key: value
        for key, value in (
            ("hold_sticker_normal", args.hold_sticker_normal),
            ("hold_sticker_tangent", args.hold_sticker_tangent),
            ("sticker_sigma_normal_mm", args.sticker_sigma_normal),
            ("sticker_sigma_tangent_mm", args.sticker_sigma_tangent),
        )
        if value is not None
    }
    overrides |= {f"use_{kind}": False for kind in ("cones", "stickers", "edges", "photogrammetry")
                  if getattr(args, f"no_{kind}")}
    if args.reference is not None:
        overrides["reference"] = "" if args.reference in ("", "scans.json") else args.reference
    if args.exclude_photogrammetry is not None:
        overrides["photogrammetry_exclude"] = ",".join(g.strip() for g in args.exclude_photogrammetry.split(",") if g.strip())
    for key in ("sticker_sigma_normal_mm", "sticker_sigma_tangent_mm"):
        if key in overrides and not overrides[key] > 0:
            print(f"error: {key} must be positive", file=sys.stderr)
            return 1
    params = replace(params, **overrides)
    if not params.variance_components and {"hold_sticker_normal", "hold_sticker_tangent"} & overrides.keys():
        print("warning: variance components are off; holding the sticker noise changes nothing", file=sys.stderr)
    if args.report and not (args.adjust_only or args.force):
        _warn_stale_edges(project, params)
        return _write_register_report(project, params, args.report, computed=False)
    try:
        if args.adjust_only:
            _warn_stale_edges(project, params)
            edges = None
        else:
            edges = compute_edges(
                project,
                params,
                force=args.force,
                progress=lambda msg, frac: print(f"[{frac:4.0%}] {msg}", flush=True),
            )
        try:
            res = adjust_project(project, params, edges, exclude_edges=exclude_edges)
        except UndeterminedScans as e:
            if not args.leave_out_undetermined:
                print(f"error: with these kinds of observation ({kinds_text({'used_observations': observation_kinds(params)})}) "
                      f"the positions of {', '.join(e.scans)} are not determined; nothing was written. "
                      "--leave-out-undetermined adjusts without them.", file=sys.stderr)
                return 1
            print(f"leaving out {', '.join(e.scans)} (not determined by these kinds of observation)")
            res = adjust_project(project, params, edges, exclude=e.scans, exclude_edges=exclude_edges)
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    from cloudet.data.registration_files import load_registration
    from cloudet.register.run import reference_text

    print(f"  reference: {reference_text(params.reference)}")
    print(f"  observations: {kinds_text({'used_observations': observation_kinds(params)})}"
          + (f"; left out (no transform): {', '.join(res.excluded)}" if res.excluded else ""))
    for (a, b), (ok, why) in res.edge_status.items():
        print(f"  edge {a} -> {b}: {'used' if ok else 'not used (' + why + ')'}")
    adj = res.adjustment
    for name, c in adj.classes.items():
        print(f"  {name:16s} n={c.count:4d} variance factor {c.variance_factor:8.3f}")
    for sid, d in adj.scans.items():
        tag = "fixed" if d.fixed else (
            f"|d|={float(np.linalg.norm(d.displacement)):.3f} mm  "
            f"std<={d.translation_std_max_mm * 1e3:.1f} um, {d.rotation_std_max_rad * 1e6:.1f} urad"
        )
        print(f"  {sid:10s} {tag}")
    ph = adj.photogrammetry
    if ph is not None and ph.covariance.size:
        sd = "held" if ph.scale_std is None else f"±{ph.scale_std * 1e6:.0f} ppm"
        print(f"  photogrammetry: {len(ph.residuals)} points, scale {ph.similarity.scale:.6f} ({sd}), "
              f"rotation ±{ph.rotation_std_rad * 1e6:.0f} urad, translation ±{ph.translation_std_mm * 1e3:.0f} um")
    elif ph is not None:
        print(f"  photogrammetry: none of its {len(ph.unused)} matched points is on a sticker a scan observes")
    if res.saved_solution_id is not None:
        print(f"warning: the adjustment did not converge; saved solution {res.saved_solution_id}. "
              "The solution in use by Measure is unchanged.", file=sys.stderr)
        return 1
    print(f"wrote {transforms_path(project)}")
    _print_suspects(load_registration(project) or {}, all_kinds=False)
    if args.check:
        code = _run_check(project)
        if code:
            return code
    if args.report:
        return _write_register_report(project, params, args.report)
    return 0


def _edge_exclusions_for_run(project: Path, pairs: list[str]) -> list:
    """The project's recorded overlaps left out, and those of ``--exclude-edge`` for this run (pairs of scans of
    scans.json; one recorded already is not repeated)."""
    from cloudet.data.overlap_exclusions import load_edge_exclusions, parse_pair, temporary_exclusions
    from cloudet.data.scans import load_scans

    recorded = load_edge_exclusions(project)
    if not pairs:
        return recorded
    scans = load_scans(project)
    known = {s.id for s in scans.scans} if scans is not None else None
    have = {e.pair for e in recorded}
    extra = [e for e in temporary_exclusions(parse_pair(t, known) for t in pairs) if e.pair not in have]
    _warn_no_edge(project, scans, [e.pair for e in extra])
    return [*recorded, *extra]


def _warn_no_edge(project: Path, scans, pairs) -> None:
    """Say on stderr when a pair to leave out has no ICP edge in the cache (it then changes nothing)."""
    from cloudet.data.overlap_exclusions import pair_text
    from cloudet.register.overlaps import load_edges

    edges = load_edges(project, scans)
    there = {frozenset(p) for p in (edges.records if edges else {})}
    for p in pairs:
        if p not in there:
            print(f"warning: no ICP edge between {pair_text(p)} is computed: leaving it out changes nothing now",
                  file=sys.stderr)


def build_edge_exclusions_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet edge-exclusions",
        description="The ICP overlaps left out of the adjustment by a decision, with why and when "
                    "(registration/excluded_edges.json). Adjust, Check and `cloudet register` leave them out; "
                    "computing the ICP again does not bring them back. Changes apply at the next Adjust.",
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="the overlaps left out, and whether the adjustment in use left them out")
    a = sub.add_parser("add", help="record an overlap as left out")
    a.add_argument("pair", metavar="SCAN-SCAN", help="the two scans, e.g. scan_13-scan_12")
    a.add_argument("--reason", required=True, help="why it is left out (required)")
    a.add_argument("--date", default=None, help="the day it was decided (YYYY-MM-DD; default today)")
    r = sub.add_parser("remove", help="use an overlap again (take it out of the record)")
    r.add_argument("pair", metavar="SCAN-SCAN", help="the two scans, e.g. scan_13-scan_12")
    return p


def _run_edge_exclusions(argv: list[str]) -> int:
    args = build_edge_exclusions_parser().parse_args(argv)
    project = Path(args.project_dir)
    writes = args.action != "list"
    return _project_command(project, writes=writes, run=lambda: _edge_exclusions_command(args, project))


def _edge_exclusions_command(args, project) -> int:
    from datetime import date as _date

    from cloudet.data.overlap_exclusions import (
        add_edge_exclusion,
        exclusions_path,
        load_edge_exclusions,
        pair_text,
        parse_pair,
        remove_edge_exclusion,
    )
    from cloudet.register.run import edge_exclusions_in_use
    from cloudet.data.scans import load_scans

    try:
        scans = load_scans(project)
        if scans is None:
            print(f"error: no scans.json in {project}", file=sys.stderr)
            return 1
        known = {s.id for s in scans.scans}
        if args.action == "list":
            cur = load_edge_exclusions(project)
            used = edge_exclusions_in_use(project)
            in_use = {e.pair for e in used} if used is not None else None
            if not cur:
                print("no overlap is recorded as left out")
            for e in cur:
                mark = "" if in_use is None else ("" if e.pair in in_use else "  (the adjustment in use still uses it)")
                print(f"{pair_text(e.pair)}  {e.date or '?'}  {e.reason}{mark}")
            for e in (used or []):
                if e.pair not in {x.pair for x in cur}:
                    print(f"{pair_text(e.pair)}  left out by the adjustment in use ({e.reason}), not recorded")
            return 0
        a, b = parse_pair(args.pair, known)
        if args.action == "add":
            if args.date is not None:
                _date.fromisoformat(args.date)
            e = add_edge_exclusion(project, a, b, args.reason, date=args.date)
            _warn_no_edge(project, scans, [e.pair])
            print(f"recorded {pair_text(e.pair)} as left out ({e.date}: {e.reason}) in {exclusions_path(project)}; "
                  "it applies at the next Adjust")
        else:
            e = remove_edge_exclusion(project, a, b)
            print(f"{pair_text(e.pair)} is used again (was: {e.reason}); it applies at the next Adjust")
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _run_check(project: Path) -> int:
    """The exact leave-one-out check of the registration in use, saved and listed."""
    from cloudet.data.store import load_settings
    from cloudet.data.registration_files import load_registration
    from cloudet.register.run import leave_one_out, leave_one_out_path
    from cloudet.register.tables import with_exact

    try:
        doc = load_registration(project)
        if doc is None:
            print(f"error: no registration in {project} (adjust first)", file=sys.stderr)
            return 1
        last = [-1.0]

        def progress(msg, frac):
            if frac - last[0] >= 0.1 or frac >= 1.0:
                last[0] = frac
                print(f"[{frac:4.0%}] {msg}", flush=True)

        res = leave_one_out(project, load_settings(project).registration, progress=progress)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("  exact check (each observation left out, adjusted again):")
    _print_suspects(with_exact(doc, res), all_kinds=True)
    print(f"wrote {leave_one_out_path(project)}")
    return 0


def _print_suspects(doc: dict, *, all_kinds: bool) -> None:
    """The leave-one-out test of the registration ``doc``: a summary per kind and the suspect
    observations, most suspect first (photogrammetry points and ICP edges; with ``all_kinds`` also cones
    and stickers)."""
    from cloudet.register.tables import LEVEL_WORDS, test_counts

    counts = test_counts(doc)
    kinds = ("photogrammetry", "cones", "stickers", "edges") if all_kinds else ("photogrammetry", "edges")
    rows = []
    for p in (doc.get("photogrammetry") or {}).get("points", []):
        rows.append(("photogrammetry", f"{p['name']} (sticker {p['marker']})", p.get("test")))
    for e in doc.get("edges", []):
        if e.get("used"):
            rows.append(("edges", f"{e['source']}–{e['target']}", e.get("test")))
    if all_kinds:
        for o in doc.get("observations", []):
            kind = "stickers" if o.get("kind") == "sticker" else "cones"
            rows.append((kind, f"{o['scan']} / {o['marker']}", o.get("test")))
    for kind in kinds:
        c = counts[kind]
        if not c["tested"]:
            continue
        n = c["strong"] + c["suspect"]
        how = "" if all_kinds else " (quick: every weight kept; --check for the exact test)"
        print(f"  leave-one-out, {kind}: {n} suspect ({c['strong']} strongly) of {c['tested']} tested{how}")
        bad = sorted((r for r in rows if r[0] == kind and r[2] and r[2]["level"] != "ok"),
                     key=lambda r: -r[2]["chi2"])
        for _k, what, t in bad:
            print(f"    {LEVEL_WORDS[t['level']]:17s} {what}: chi2 {t['chi2']:.1f} ({t['dof']} dof), p {t['p']:.2g}")


def _warn_stale_edges(project: Path, params) -> None:
    """Say on stderr when the saved ICP edges no longer match the clouds or the ICP settings, or
    pairs are left to compute (a cancelled run): when ``compute_edges`` would compute anything."""
    from cloudet.register.overlap_cache import edge_freshness

    try:
        f = edge_freshness(project, params)
    except (OSError, ValueError) as e:
        print(f"warning: could not check whether the saved ICP edges are up to date ({e})", file=sys.stderr)
        return
    if not f.computed:
        print(f"warning: no ICP edges are saved; compute them with `cloudet register {project}`", file=sys.stderr)
        return
    if not f.stale:
        return
    why = []
    if f.params_changed:
        why.append("the ICP settings changed since")
    elif f.stale_scans and f.legacy_unverified:
        why.append(f"the clouds of {', '.join(f.stale_scans)} cannot be checked: the edges were saved in the "
                   "older form, by a path the clouds are not at now (the project was moved)")
    elif f.stale_scans:
        why.append(f"the clouds of {', '.join(f.stale_scans)} changed since")
    if f.missing_pairs:
        why.append(f"{len(f.missing_pairs)} pair(s) were never computed (a cancelled run?)")
    print(f"warning: the saved ICP edges are stale ({'; '.join(why)}); compute them again and adjust "
          f"with `cloudet register {project}`", file=sys.stderr)


def _write_register_report(project: Path, params, path: str, *, computed: bool = True) -> int:
    from cloudet.register.report import format_report, registration_report

    try:
        with capture_reads() as reads:
            rep = registration_report(project, params)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = Path(path)
    out.write_text(format_report(rep), encoding="utf-8")
    body = json.loads(json.dumps(rep, default=float))
    write_export(out.with_suffix(".json"), "registration_report", body, inputs=record_inputs(project, reads))
    if not computed:
        print(f"nothing was computed: the report of the saved registration "
              f"(transforms.json of {rep.get('transforms_created', '?')})")
    print(f"wrote {out} and {out.with_suffix('.json')}")
    return 0


def _run_migrate(argv: list[str]) -> int:
    args = build_migrate_parser().parse_args(argv)
    project = Path(args.project_dir)
    writes = not args.dry_run
    return _project_command(project, writes=writes, run=lambda: _migrate_command(args, project))


def _migrate_command(args, project) -> int:
    from cloudet.data.schema import MigrationError, migrate_project

    if not project.is_dir():
        print(f"error: project directory not found: {project}", file=sys.stderr)
        return 1
    errors: list[str] = []
    try:
        changed = migrate_project(
            project,
            recipe_path=args.recipe,
            geometry_path=args.geometry,
            dry_run=args.dry_run,
        )
    except MigrationError as e:  # the others were migrated: say both
        changed, errors = e.changed, e.errors
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    verb = "would update" if args.dry_run else "updated"
    if changed:
        print(f"{verb} {len(changed)} file(s):")
        for path in changed:
            print(f"  {path}")
    elif not errors:
        print("nothing to migrate")
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    return 1 if errors else 0


def build_cache_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet cache",
        description=(
            "Prepare the display points and the pick index of every scan of a "
            "multi-scan project (scans/<id>/cache), so opening a scan in the app "
            "only loads them. Up-to-date caches are kept unless --force."
        ),
    )
    p.add_argument("project", help="multi-scan project folder (with scans.json)")
    p.add_argument("--scan", action="append", default=None, metavar="ID", help="only these scans (repeatable)")
    p.add_argument("--force", action="store_true", help="rebuild even if the caches are up to date")
    return p


def _run_cache(argv: list[str]) -> int:
    args = build_cache_parser().parse_args(argv)
    root = Path(args.project)
    project = root
    writes = True
    return _project_command(project, writes=writes, run=lambda: _cache_command(args, root))


def _cache_command(args, root) -> int:
    import time

    from cloudet.data.scan_projects import build_scan_caches
    from cloudet.data.scans import load_scans

    scans = load_scans(root)
    if scans is None:
        print(f"error: {root} has no scans.json (cache works on multi-scan projects)", file=sys.stderr)
        return 1
    wanted = [s for s in scans.enabled() if args.scan is None or s.id in args.scan]
    unknown = sorted(set(args.scan or ()) - {s.id for s in scans})
    if unknown:
        print(f"error: unknown scan(s): {', '.join(unknown)}", file=sys.stderr)
        return 1
    disabled = sorted(set(args.scan or ()) - {s.id for s in scans.enabled()})
    if disabled:
        print(f"error: disabled scan(s): {', '.join(disabled)} (enable them in scans.json)", file=sys.stderr)
        return 1
    failed = 0
    for scan in wanted:
        t0 = time.perf_counter()
        try:
            r = build_scan_caches(root, scan, force=args.force)
        except (OSError, ValueError) as e:
            print(f"error: {scan.id}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(
            f"{scan.id}: display {r['display']}, pick index {r['grid']} "
            f"({r['n_points']:,} points, {time.perf_counter() - t0:.1f} s)",
            flush=True,
        )
    return 1 if failed else 0


def _convert_output_paths(inputs: list[Path], output: str | None) -> list[Path]:
    if output is None:
        return [p.with_suffix(".ply") for p in inputs]
    out = Path(output)
    if len(inputs) == 1 and out.suffix.lower() == ".ply":
        return [out]
    if out.suffix.lower() == ".ply":
        raise ValueError("-o must be a directory when converting several inputs")
    return [out / (p.stem + ".ply") for p in inputs]


def _run_convert(argv: list[str]) -> int:
    from cloudet.data.cloud_conversion import text_xyz_to_ply

    args = build_convert_parser().parse_args(argv)
    inputs = [Path(p) for p in args.inputs]
    try:
        outputs = _convert_output_paths(inputs, args.output)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    failed = 0
    for src, dst in zip(inputs, outputs):
        if dst.exists() and not args.force:
            print(f"skip {src} ({dst} exists; use --force to overwrite)")
            continue
        try:
            r = text_xyz_to_ply(
                src,
                dst,
                delimiter=args.delimiter,
                chunk_rows=args.chunk_rows,
                overwrite=args.force,
            )
        except (OSError, ValueError) as e:
            print(f"error: {src}: {e}", file=sys.stderr)
            failed += 1
            continue
        lo = ", ".join(f"{v:.3f}" for v in r.bbox_min)
        hi = ", ".join(f"{v:.3f}" for v in r.bbox_max)
        print(f"converted {r.src} -> {r.dst}  ({r.n_points} points; bbox [{lo}] .. [{hi}])")
    return 1 if failed else 0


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


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] in ("-h", "--help"):
        build_app_parser().parse_args(argv)
        return 0

    if argv and argv[0] == "version":
        print(cloudet.__version__)
        return 0

    if argv and argv[0] == "register":
        return _run_register(argv[1:])

    if argv and argv[0] == "edge-exclusions":
        return _run_edge_exclusions(argv[1:])

    if argv and argv[0] == "reduce":
        return _run_reduce(argv[1:])

    if argv and argv[0] == "photogrammetry":
        return _run_photogrammetry(argv[1:])

    if argv and argv[0] == "evaluate-faces":
        return _run_evaluate_faces(argv[1:])

    if argv and argv[0] == "check-overlap":
        return _run_check_overlap(argv[1:])

    if argv and argv[0] == "faces":
        return _run_faces(argv[1:])

    if argv and argv[0] == "face-gap":
        return _run_face_gap(argv[1:])

    if argv and argv[0] == "objects":
        return _run_objects(argv[1:])


    if argv and argv[0] == "migrate":
        return _run_migrate(argv[1:])

    if argv and argv[0] == "convert":
        return _run_convert(argv[1:])

    if argv and argv[0] == "cache":
        return _run_cache(argv[1:])

    if argv and argv[0] in REMOVED_COMMANDS:
        print(f"error: 'cloudet {argv[0]}' was removed: {REMOVED_COMMANDS[argv[0]]}", file=sys.stderr)
        return 2

    args = build_app_parser().parse_args(argv)
    return _run_app(args)


# subcommands that are gone, with what replaces them (never read as a project folder to open)
REMOVED_COMMANDS = {"pair-diff": "use the Review dock in Register (the gap between scans at a picked face)"}


if __name__ == "__main__":
    raise SystemExit(main())
