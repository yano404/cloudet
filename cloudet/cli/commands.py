"""Dispatch command-line operations and open the application on request."""

from __future__ import annotations

import argparse
import sys

import cloudet
from cloudet.cli import photogrammetry, registration, review, storage
from cloudet.cli.project import run_project_command
from cloudet.cli import survey


def build_app_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet",
        description=(
            "Survey tool: open a project and extract planar faces "
            "from a point cloud (pick, fit, residual QC, save)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  cloudet --cloud scan.ply\n"
            "  cloudet ~/surveys/run1 --cloud scan.ply\n"
            "  cloudet register ~/surveys/run1\n"
            "  cloudet measure faces ~/surveys/run1\n"
            "  cloudet measure build ~/surveys/run1 --recipe recipe.json\n"
            "  cloudet migrate ~/surveys/run1 --dry-run\n"
            "  cloudet convert scan_1.txt scan_2.txt -o ply/\n"
            "  cloudet version\n"
        ),
    )
    p.add_argument(
        "project_dir",
        nargs="?",
        help="project directory (created if missing). Omit it to choose a project in the window.",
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
    # Import Qt only when launching the application window.
    try:
        from cloudet.gui.window import run
    except ImportError as e:
        print(
            f"error: the Qt UI requires PySide6 + pyvista + pyvistaqt ({e})\n"
            'install with: pip install -e .',
            file=sys.stderr,
        )
        return 1
    return run(args.project_dir, cloud_path=args.cloud)


PROJECT_COMMANDS = {
    "register": (registration.build_register_parser, registration.run_register),
    "edge-exclusions": (registration.build_edge_exclusions_parser, registration.run_edge_exclusions),
    "check-overlap": (review.build_check_overlap_parser, review.run_check_overlap),
    "measure": (survey.build_measure_parser, survey.run_measure),
    "evaluate-faces": (review.build_evaluate_faces_parser, review.run_evaluate_faces),
    "objects": (review.build_objects_parser, review.run_objects),
    "photogrammetry": (photogrammetry.build_photogrammetry_parser, photogrammetry.run_photogrammetry),
    "face-gap": (review.build_face_gap_parser, review.run_face_gap),
    "migrate": (storage.build_migrate_parser, storage.run_migrate),
    "convert-project": (storage.build_convert_project_parser, storage.run_convert_project),
    "convert": (storage.build_convert_parser, storage.run_convert),
    "cache": (storage.build_cache_parser, storage.run_cache),
}


# subcommands that are gone, with what replaces them (never read as a project folder to open)
REMOVED_COMMANDS = {
    "pair-diff": "use the Review dock in Register (the gap between scans at a picked face)",
    "reduce": "use 'cloudet measure build' with a recipe that binds object face IDs",
    "faces": "assign Mark planes to object faces in Register; use 'cloudet measure faces' to measure them",
}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] in ("-h", "--help"):
        build_app_parser().parse_args(argv)
        return 0

    if argv and argv[0] == "version":
        print(cloudet.__version__)
        return 0

    if argv and argv[0] in PROJECT_COMMANDS:
        parser, run = PROJECT_COMMANDS[argv[0]]
        return run_project_command(argv[0], parser().parse_args(argv[1:]), run)

    if argv and argv[0] in REMOVED_COMMANDS:
        print(f"error: 'cloudet {argv[0]}' was removed: {REMOVED_COMMANDS[argv[0]]}", file=sys.stderr)
        return 2

    args = build_app_parser().parse_args(argv)
    return _run_app(args)
