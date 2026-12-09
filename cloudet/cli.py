"""Dispatch command-line operations and open the application on request."""

from __future__ import annotations

import argparse
import json
import sys

import cloudet
from cloudet.data.formats import load_payload


from cloudet.cli_measure import _run_evaluate_faces, _run_objects, _run_reduce, build_reduce_parser
from cloudet.cli_photogrammetry import _run_photogrammetry
from cloudet.cli_registration import _run_check_overlap, _run_edge_exclusions, _run_register
from cloudet.cli_review import _run_face_gap, _run_faces
from cloudet.cli_storage import _run_cache, _run_convert, _run_migrate, build_migrate_parser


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
            "  cloudet measure faces ~/surveys/run1\n"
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

    if argv and argv[0] == "measure":
        from cloudet.measure.cli_survey import run_measure

        return run_measure(argv[1:])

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
