"""Cli storage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from cloudet.cli_project import (_project_command)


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
