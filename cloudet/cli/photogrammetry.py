"""Import photogrammetry and report its matches to measured stickers."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

from cloudet.data.exports import write_export
from cloudet.data.files import capture_reads
from cloudet.data.photo_edits import save_imported_points
from cloudet.data.photo_tables import describe_photogrammetry, read_photogrammetry_csv
from cloudet.data.photogrammetry import PhotoSet, photogrammetry_path
from cloudet.data.records import record_inputs
from cloudet.data.settings import load_settings
from cloudet.register.centres import compare_centres, format_comparison
from cloudet.register.photo_matching import match_project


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


def run_photogrammetry(args) -> int:
    """Dispatch point import, matching, or comparison of saved centre estimates."""
    project = Path(args.project_dir)

    params = load_settings(project).registration
    try:
        if args.action == "import":
            units = args.units or params.photogrammetry_units
            with capture_reads() as records:
                points = read_photogrammetry_csv(args.file, units=units)
            path, old = save_imported_points(project, PhotoSet(points), args.file, inputs=record_inputs(project, records))
            lines = describe_photogrammetry(points, units=units, default_sigma_mm=params.photogrammetry_sigma_mm)
            print(f"read {lines[0]} into {path}" + (f" (replaced {len(old.points)})" if old is not None else ""))
            for line in lines[1:]:
                print(f"  {line}")
            if (project / "registration" / "photogrammetry_matches.json").is_file():
                print("note: match again: pairs of points that changed stop the adjustment until then")
            return 0
        if args.action == "compare-centres":

            with (capture_reads() if args.json else nullcontext()) as reads:
                res = compare_centres(project, params)
            print(format_comparison(res), end="")
            if args.json:
                write_export(args.json, "sticker_centres", res.centre_comparison_payload(), project=project, inputs=record_inputs(project, reads))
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
