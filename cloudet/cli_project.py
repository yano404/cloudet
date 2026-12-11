"""Resolve a command's project access before it runs."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys

from cloudet.data.files import project_reader
from cloudet.data.osfiles import glob_files, list_dir
from cloudet.data.presence import project_cli_writer


def _changes_project(command, args) -> bool:
    if command == "register":
        return not args.report or args.adjust_only or args.force or args.check or args.restore_previous
    if command == "measure":
        return args.command not in ("diff", "export")
    if command == "edge-exclusions":
        return args.action != "list"
    if command == "photogrammetry":
        return args.action != "compare-centres"
    if command == "faces":
        return args.cmd in ("add", "remove", "rename")
    if command == "migrate":
        return not args.dry_run
    return command == "cache"


def _outputs(command, args) -> tuple[Path, ...]:
    if command == "convert":
        from cloudet.data.cloud_conversion import conversion_output_paths

        return tuple(conversion_output_paths([Path(path) for path in args.inputs], args.output))
    if command == "reduce" and not (args.check or args.suggest_faces):
        from cloudet.measure.geometry_records import geometry_summary_path

        output = Path(args.output)
        return output, geometry_summary_path(output)
    if command == "register" and args.report:
        output = Path(args.report)
        return output, output.with_suffix(".json")
    if command == "migrate" and not args.dry_run:
        return tuple(Path(value) for value in (args.recipe, args.geometry) if value)
    if command in ("face-gap", "check-overlap"):
        directory = Path(args.out)
        redirected = tuple(child for child in list_dir(directory) if child.is_symlink()) if directory.is_dir() else ()
        return directory, *redirected
    if command == "faces" and args.cmd == "recipe":
        return (Path(args.output),)
    if command == "measure" and args.command == "export":
        return (Path(args.output),)
    if command in ("evaluate-faces", "photogrammetry") and getattr(args, "json", None):
        return (Path(args.json),)
    return ()


def _destination_projects(destination: Path, source: Path | None):
    """Find the project roots containing the destination or its resolved target."""
    found = set()
    for path in {destination.absolute(), destination.resolve()}:
        for directory in (path, *path.parents):
            if (directory == source or (directory / "scans.json").is_file()
                    or (directory / "manifest.json").is_file() or (directory / "groups").is_dir()
                    or (directory.is_dir() and next(glob_files(directory, ".cloudet-open-*.json"), None) is not None)):
                found.add(directory.resolve())
    return found


def run_project_command(command, args, run) -> int:
    """Acquire editing rights for project writes and reject interrupted read inputs."""
    source_arg = getattr(args, "project_dir", None) or getattr(args, "project", None)
    source = Path(source_arg).resolve() if source_arg is not None else None
    try:
        with ExitStack() as access:
            writers = set()
            if source is not None and _changes_project(command, args):
                writers.add(source)
            for target in _outputs(command, args):
                writers.update(_destination_projects(target, source))
            for writer in sorted(writers):
                access.enter_context(project_cli_writer(writer))
            if source is not None and source not in writers:
                access.enter_context(project_reader(source))
            return run(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
