"""Command-line presentation of survey measurements."""

import argparse
import sys

import numpy as np

from cloudet.measure.measure_survey import measure_survey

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


def run_measure(argv):
    """Read and report the measured faces of a project."""
    parser = argparse.ArgumentParser(prog="cloudet measure")
    commands = parser.add_subparsers(dest="command", required=True)
    faces = commands.add_parser("faces", help="report face uncertainties")
    faces.add_argument("project")
    faces.add_argument("--solution", default="", help="read this saved adjustment instead of the current one")
    args = parser.parse_args(argv)
    try:
        result = measure_survey(args.project, solution=args.solution)
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    _print_faces(result)
    return 0
