"""Command-line presentation of survey measurements."""

import argparse
from pathlib import Path
import sys

import numpy as np

from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.reduction_session import load_recipe
from cloudet.measure.source_comparison import SIGNIFICANCE, compare_survey
from cloudet.measure.survey_assembly import build_survey

FACE_COMPONENTS = ("combined", "connection", "fit", "photogrammetry", "assumed_error")


def _print_faces(result):
    print(f"Solution {result.solution_id} ({result.frame})")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print("Face | Source | Component | Position 1σ (µm) | Tilt u / v 1σ (µrad)")
    for face in result.faces:
        label = f"{face.face_id} ({face.name})"
        for source in face.sources:
            connection = source.derivative @ result.shared.connection @ source.derivative.T
            photo = source.derivative @ result.shared.photogrammetry @ source.derivative.T + source.photo_noise
            combined = None if source.fit is None else connection + photo + source.fit
            parts = dict(combined=combined, connection=connection, fit=source.fit, photogrammetry=photo)
            _print_components(label, source.label, parts)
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
        height, tilt_u, tilt_v = np.sqrt(np.maximum(np.diag(covariance), 0)) * 1_000
        text = "δ assumed" if name == "assumed_error" else name
        print(f"{label} | {source} | {text} | {height:.3f} | {tilt_u:.3f} / {tilt_v:.3f}")


def _number(value, scale=1.):
    return "—" if value is None else f"{value * scale:.4g}"


def _print_comparisons(result, face_id):
    print(f"Solution {result.solution_id} ({result.frame})")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    print("Face | Source | Δ (µm) | 1σ (µm) | p | Δ tilts (mrad) | 1σ tilts (mrad) | tilt p")
    for face, compared in compare_survey(result, face_id):
        for source in compared:
            tilts = " / ".join(map(_number, source.tilt_mrad or (None, None)))
            sigmas = " / ".join(map(_number, source.tilt_sigma_mrad or (None, None)))
            print(f"{face.face_id} | {source.label} | {_number(source.difference_mm, 1_000)} | "
                  f"{_number(source.sigma_mm, 1_000)} | {_number(source.position_p)} | {tilts} | "
                  f"{sigmas} | {_number(source.tilt_p)}")
            if source.advice:
                print(f"  {source.advice}")
            for point in source.points:
                mark = " [check assignment]" if point.p is not None and point.p < SIGNIFICANCE else ""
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
            print(f"  {label} 1σ: {_vector(part['sigma'])}")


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


def _load_assembly_recipe(project, explicit):
    path = Path(project) / "objects" / "measure_recipe.json" if explicit is None else Path(explicit)
    return load_recipe(path) if explicit is not None or path.is_file() else None


def run_measure(argv):
    """Read and report the measured faces and source comparisons of a project."""
    parser = argparse.ArgumentParser(prog="cloudet measure")
    commands = parser.add_subparsers(dest="command", required=True)
    faces = commands.add_parser("faces", help="report face uncertainties")
    compare = commands.add_parser("compare", help="check the agreement of face sources")
    build = commands.add_parser("build", help="construct and measure geometry from faces")
    for command in (faces, compare, build):
        command.add_argument("project")
        command.add_argument("--solution", default="", help="read this saved adjustment instead of the current one")
    compare.add_argument("--face", help="restrict the report to this face ID")
    build.add_argument("--recipe", help="geometry recipe with face IDs")
    args = parser.parse_args(argv)
    try:
        result = measure_survey(args.project, solution=args.solution)
        if args.command == "compare":
            _print_comparisons(result, args.face)
        elif args.command == "build":
            assembly = build_survey(result, _load_assembly_recipe(args.project, args.recipe))
            _print_assembly(result, assembly)
        else:
            _print_faces(result)
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
