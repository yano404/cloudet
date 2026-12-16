"""Command-line presentation of survey measurements."""

import argparse
import sys

import numpy as np

from cloudet.data.survey.assembly_rows import covariance_standard_errors
from cloudet.measure.face_covariance import FACE_COMPONENTS, covariance_parts_of_source, face_standard_errors
from cloudet.measure.measure_export import export_measure, geometry_summary_path
from cloudet.measure.measure_records import compare_measure_results
from cloudet.data.survey.investigations import Investigation
from cloudet.measure.survey_workflow import run_survey

def _print_faces(result):
    print(f"Solution {result.solution_id} ({result.frame})")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print("Face | Source | Component | Position 1σ (µm) | Tilt u / v 1σ (µrad)")
    for face in result.faces:
        label = f"{face.face_id} ({face.name})"
        for source in face.sources:
            _print_components(label, source.label, covariance_parts_of_source(source, result.shared))
        _print_components(label, "face", face.covariance, face.assumed_error_mm)
        for warning in face.warnings:
            print(f"Warning ({face.face_id}): {warning}")


def _print_components(label, source, parts, assumed=None):
    if parts is None:
        print(f"{label} | {source} | combined | unavailable | unavailable")
        return
    for name in FACE_COMPONENTS:
        if name not in parts or name == "assumed_error" and assumed is None:
            continue
        covariance = parts[name]
        if covariance is None:
            print(f"{label} | {source} | {name} | unavailable | unavailable")
            continue
        height, tilt_u, tilt_v = face_standard_errors(covariance)
        text = "δ assumed" if name == "assumed_error" else name
        print(f"{label} | {source} | {text} | {height:.3f} | {tilt_u:.3f} / {tilt_v:.3f}")


def _number(value, scale=1.):
    return "—" if value is None else f"{value * scale:.4g}"


def _print_comparisons(result, comparisons, face_id):
    print(f"Solution {result.solution_id} ({result.frame})")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print("Face | Source | Δ (µm) | 1σ (µm) | p | Δ tilts (mrad) | 1σ tilts (mrad) | tilt p")
    for face, compared in comparisons:
        if face_id is not None and face.face_id != face_id:
            continue
        for source in compared:
            tilts = " / ".join(map(_number, source.tilt_mrad or (None, None)))
            sigmas = " / ".join(map(_number, source.tilt_sigma_mrad or (None, None)))
            print(f"{face.face_id} | {source.label} | {_number(source.difference_mm, 1_000)} | "
                  f"{_number(source.sigma_mm, 1_000)} | {_number(source.position_p)} | {tilts} | "
                  f"{sigmas} | {_number(source.tilt_p)}")
            if source.investigation is Investigation.ONE_SOURCE:
                print("  tilt not checked (one source)")
            elif source.investigation is Investigation.UNAVAILABLE:
                print("  comparison unavailable")
            for point in source.points:
                mark = " [differs from the fitted face]" if point.disagrees else ""
                print(f"  {point.name}: Δ {_number(point.difference_mm, 1_000)} µm, "
                      f"1σ {_number(point.sigma_mm, 1_000)} µm, p {_number(point.p)}{mark}")
        for warning in face.warnings:
            print(f"Warning ({face.face_id}): {warning}")


def _vector(values):
    return ", ".join(_number(value) for value in values)


def _print_uncertainty(entry):
    for name in FACE_COMPONENTS:
        part = entry.get("uncertainty", {}).get(name)
        if part is not None:
            label = "δ assumed" if name == "assumed_error" else name
            print(f"  {label} 1σ: {_vector(covariance_standard_errors(part['covariance']))}")


def _print_entities(planes, lines, points, *, uncertainty):
    for name, plane in planes.items():
        print(f"Plane {name}: normal ({_vector(plane['normal'])}), offset {_number(plane['d'])} mm")
        if uncertainty:
            _print_uncertainty(plane)
    for name, line in lines.items():
        print(f"Line {name}: point ({_vector(line['point'])}) mm, direction ({_vector(line['direction'])})")
        if uncertainty:
            _print_uncertainty(line)
    for name, point in points.items():
        print(f"Point {name}: ({_vector(point['xyz'])}) mm")
        if uncertainty:
            _print_uncertainty(point)


def _print_assembly(result, assembly):
    print(f"Solution {result.solution_id} ({result.frame})")
    _print_entities(assembly.planes, assembly.lines, assembly.points, uncertainty=True)
    for measurement in assembly.measurements:
        print(f"{measurement['label']}: {_number(measurement['value'])} {measurement['unit']}")
        _print_uncertainty(measurement)
    if assembly.aligned is not None:
        print("Display coordinates (selected axis aligned to +Z)")
        _print_entities(**assembly.aligned, uncertainty=False)
    for warning in assembly.warnings:
        print(f"Warning: {warning}")


def _print_differences(project, first, second):
    before, after, values, notes = compare_measure_results(project, first, second)
    print(f"Solution {after} minus {before}")
    print("Quantity | Δ | Unit")
    for name, difference, unit in values:
        print(f"{name} | {_number(difference)} | {unit}")
    for note in notes:
        print(note)


def build_measure_parser() -> argparse.ArgumentParser:
    """Define commands for measuring, recording and comparing survey results."""
    parser = argparse.ArgumentParser(prog="cloudet measure")
    commands = parser.add_subparsers(dest="command", required=True)
    faces = commands.add_parser("faces", help="report face uncertainties")
    compare = commands.add_parser("compare", help="check the agreement of face sources")
    build = commands.add_parser("build", help="construct and measure geometry from faces")
    diff = commands.add_parser("diff", help="compare recorded results from two solutions")
    export = commands.add_parser("export", help="write the recorded dimensions and selected constructions as JSON")
    for command in (faces, compare, build):
        command.add_argument("project")
        command.add_argument("--solution", default="", help="read this saved adjustment instead of the current one")
    compare.add_argument("--face", help="restrict the report to this face ID")
    build.add_argument("--recipe", help="geometry recipe with face IDs")
    diff.add_argument("project")
    diff.add_argument("first")
    diff.add_argument("second")
    export.add_argument("project")
    export.add_argument("output", help="destination JSON file")
    export.add_argument("--solution", default="", help="export this saved adjustment instead of the current one")
    export.add_argument("--item", action="append", help="restrict to this marked quantity ID; may be repeated")
    export.add_argument("--aligned", action="store_true", help="also write aligned-frame coordinates")
    return parser


def run_measure(args) -> int:
    """Read and report the measured faces and source comparisons of a project."""
    try:
        if args.command == "diff":
            _print_differences(args.project, args.first, args.second)
            return 0
        if args.command == "export":
            output = export_measure(args.project, args.output, solution=args.solution, chosen=args.item,
                                    aligned=args.aligned)
            print(f"Exported: {output} and {geometry_summary_path(output)}")
            return 0
        run = run_survey(args.project, solution=args.solution, recipe_path=getattr(args, "recipe", None),
                         required_face=getattr(args, "face", None))
        if args.command == "compare":
            _print_comparisons(run.measurement, run.comparisons, args.face)
        elif args.command == "build":
            _print_assembly(run.measurement, run.assembly)
        else:
            _print_faces(run.measurement)
        print(f"Recorded: {run.saved}")
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
