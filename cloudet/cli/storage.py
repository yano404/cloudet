"""Command-line point-cloud conversion and scan caching."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from cloudet.data.cloud_conversion import text_xyz_to_ply
from cloudet.data.scan_projects import build_scan_caches
from cloudet.data.scans import load_scans


def build_convert_parser() -> argparse.ArgumentParser:
    """Accept source clouds, output paths and text decoding options."""
    parser = argparse.ArgumentParser(
        prog="cloudet convert",
        description=(
            "Convert text point clouds (x,y,z per line; comma, tab, semicolon "
            "or whitespace separated) to double-precision binary PLY. Input is "
            "streamed, so file size is not limited by memory. Existing outputs "
            "are skipped unless --force is given."
        ),
    )
    parser.add_argument("inputs", nargs="+", type=Path, metavar="INPUT", help="text point cloud file(s)")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "output file (single input, ending in .ply) or output directory "
            "(created if missing; default: next to each input, with a .ply suffix)"
        ),
    )
    parser.add_argument(
        "--delimiter",
        choices=("auto", "comma", "semicolon", "tab", "space"),
        default="auto",
        help="column separator (default: auto-detect from the first data line)",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=4_000_000,
        metavar="N",
        help="rows parsed per chunk (default: 4000000)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing output files",
    )
    return parser


def build_cache_parser() -> argparse.ArgumentParser:
    """Accept the project and scans whose caches should be prepared."""
    parser = argparse.ArgumentParser(
        prog="cloudet cache",
        description=(
            "Prepare the display points and the pick index of every scan of a "
            "multi-scan project (scans/<id>/cache), so opening a scan in the app "
            "only loads them. Up-to-date caches are kept unless --force."
        ),
    )
    parser.add_argument("project", help="multi-scan project folder (with scans.json)")
    parser.add_argument("--scan", action="append", default=None, metavar="ID", help="only these scans (repeatable)")
    parser.add_argument("--force", action="store_true", help="rebuild even if the caches are up to date")
    return parser


def run_cache(args) -> int:
    """Prepare and report the display and pick caches for selected scans."""
    root = Path(args.project)

    scans = load_scans(root)
    if scans is None:
        print(f"error: {root} has no scans.json (cache works on multi-scan projects)", file=sys.stderr)
        return 1
    selected_scans = [scan for scan in scans.enabled() if args.scan is None or scan.id in args.scan]
    unknown = sorted(set(args.scan or ()) - {scan.id for scan in scans})
    if unknown:
        print(f"error: unknown scan(s): {', '.join(unknown)}", file=sys.stderr)
        return 1
    disabled = sorted(set(args.scan or ()) - {scan.id for scan in scans.enabled()})
    if disabled:
        print(f"error: disabled scan(s): {', '.join(disabled)} (enable them in scans.json)", file=sys.stderr)
        return 1
    failed = 0
    for scan in selected_scans:
        start_time = time.perf_counter()
        try:
            cache = build_scan_caches(root, scan, force=args.force)
        except (OSError, ValueError) as e:
            print(f"error: {scan.id}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(
            f"{scan.id}: display {cache['display']}, pick index {cache['grid']} "
            f"({cache['n_points']:,} points, {time.perf_counter() - start_time:.1f} s)",
            flush=True,
        )
    return 1 if failed else 0


def run_convert(args, destinations) -> int:
    """Convert each input to the destination for which writing was authorised."""

    failed = 0
    for source, destination in zip(args.inputs, destinations, strict=True):
        if destination.exists() and not args.force:
            print(f"skip {source} ({destination} exists; use --force to overwrite)")
            continue
        try:
            converted = text_xyz_to_ply(
                source,
                destination,
                delimiter=args.delimiter,
                chunk_rows=args.chunk_rows,
                overwrite=args.force,
            )
        except (OSError, ValueError) as e:
            print(f"error: {source}: {e}", file=sys.stderr)
            failed += 1
            continue
        minimum = ", ".join(f"{v:.3f}" for v in converted.bbox_min)
        maximum = ", ".join(f"{v:.3f}" for v in converted.bbox_max)
        print(f"converted {converted.src} -> {converted.dst}  "
              f"({converted.n_points} points; bbox [{minimum}] .. [{maximum}])")
    return 1 if failed else 0
