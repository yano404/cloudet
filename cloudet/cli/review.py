"""Command-line review of registered scans and saved Mark planes."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from cloudet.core.se3 import transform_rows
from cloudet.core.surface_sections import SECTION_BAND_MM, SECTION_SMOOTH_MM as SMOOTH_MM
from cloudet.data.exports import write_export
from cloudet.data.files import capture_reads
from cloudet.data.formats import TRANSFORMS, load_payload
from cloudet.data.pose_files import load_pose_covariance
from cloudet.data.records import record_inputs
from cloudet.data.registration_files import transforms_path
from cloudet.data.scan_colours import scan_colour
from cloudet.data.scan_projects import scan_display_xyz
from cloudet.data.scans import load_scans
from cloudet.data.settings import CLI_DISPLAY_SETTINGS
from cloudet.register.face_gap import FaceGapOptions, face_gap_project
from cloudet.register.face_plot import save_pictures
from cloudet.register.object_report import format_object_report
from cloudet.register.object_report_inputs import object_report_inputs
from cloudet.register.overlap_analysis import check_overlap, write_overlap
from cloudet.register.overlaps import load_edges
from cloudet.register.saved_plane_review import evaluate_faces
from cloudet.register.surface_error import estimate_delta
from cloudet.surfaces.constants import GAP_CUBE_MM as CUBE_MM, GAP_MAX_CUBE_MM as MAX_CUBE_MM
from cloudet.surfaces.face_collection import FaceSeed, RegionOptions
from cloudet.surfaces.face_crops import CropCache
from cloudet.surfaces.face_sampling import datum_words


def build_check_overlap_parser() -> argparse.ArgumentParser:
    """Surface differences where two registered scans overlap (read only)."""

    parser = argparse.ArgumentParser(
        prog="cloudet check-overlap",
        description="Where two registered scans overlap: their surfaces' differences per block_mm cube (µm) "
                    "against the predicted 1σ from the pose covariance, the tilt between them, and the ratio. "
                    "Reads the clouds, transforms.json and covariance.npz; writes only into --out.")
    parser.add_argument("project_dir")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="a pair of scan ids")
    parser.add_argument("--all-edges", action="store_true", help="every saved ICP edge (accepted or not)")
    parser.add_argument("--out", required=True, metavar="DIR", help="json and csv per pair, summary.md")
    return parser


def run_check_overlap(args) -> int:
    """Check the requested scan pairs and write their results to the output directory."""
    root = Path(args.project_dir)
    pairs = [tuple(pair) for pair in args.pair]
    edge_info = {}
    try:
        with capture_reads() as reads:
            registration = load_payload(transforms_path(root), TRANSFORMS)
            for edge in registration.get("edges") or []:
                edge_info[(edge["source"], edge["target"])] = edge
            if args.all_edges:
                edges = load_edges(root, load_scans(root))
                if edges is None or not edges.records:
                    print("no ICP edges are saved")
                else:
                    pairs += [pair for pair in edges.records if pair not in pairs]
            if not pairs:
                print("nothing to check: give --pair A B or --all-edges")
                return 0 if args.all_edges else 2
            clouds: dict = {}
            results = []
            for source, target in pairs:
                result = check_overlap(root, source, target, clouds=clouds)
                edge = edge_info.get((source, target)) or edge_info.get((target, source))
                if edge:
                    result.summary["edge"] = {k: edge[k] for k in ("used", "reason", "chi2", "dof") if k in edge}
                results.append(result)
                remaining_scans = {scan for pair in pairs[len(results):] for scan in pair}
                for scan in [scan for scan in clouds if scan not in remaining_scans]:
                    del clouds[scan]
        write_overlap(results, args.out, project=root, inputs=record_inputs(root, reads))
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print((Path(args.out) / "summary.md").read_text(encoding="utf-8"))
    return 0


def _display_points(root: Path, scans) -> dict:
    """Sample scans with fixed display limits for command-line face screening."""
    display_settings = CLI_DISPLAY_SETTINGS
    transforms = load_pose_covariance(root).transforms
    scans_by_id = {scan.id: scan for scan in load_scans(root).scans}
    display_points = {}
    for scan_id in scans:
        if scan_id not in transforms or scan_id not in scans_by_id:
            continue
        xyz = scan_display_xyz(root, scans_by_id[scan_id], voxel_size=display_settings.display_voxel_size_mm,
                               max_points=display_settings.display_max_points,
                               backend=display_settings.display_downsample_backend, cache=False)
        if len(xyz) > display_settings.overlay_max_points:
            indices = np.random.default_rng(0).choice(len(xyz), size=display_settings.overlay_max_points, replace=False)
            xyz = xyz[np.sort(indices)]
        display_points[scan_id] = transform_rows(transforms[scan_id], xyz)
    return display_points


def build_face_gap_parser() -> argparse.ArgumentParser:
    """A picked face and the shown scans' surfaces against it, as Register's Review dock shows them."""

    parser = argparse.ArgumentParser(
        prog="cloudet face-gap",
        description="Mark's pick on scan S's source points at a place of the registered frame (not saved); every "
                    "scan's points on the face (S's too) and their heights from its plane (µm; + = nearer the camera); "
                    "per other scan, the median of its gaps to S in the same 5 mm bins, spread, tilt and predicted 1σ; "
                    "pictures (the points with heights × k, the projection with the section's band and every scan's "
                    "points near the section's line) and json. Reads only.")
    parser.add_argument("project_dir")
    parser.add_argument("--scan", required=True, help="S: the scan picked")
    parser.add_argument("--at", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="the pick (registered, mm)")
    parser.add_argument("--view-dir", nargs=3, type=float, required=True, metavar=("DX", "DY", "DZ"),
                   help="the camera's viewing direction (camera → scene)")
    parser.add_argument("--view-up", nargs=3, type=float, default=[0.0, 0.0, 1.0], metavar=("UX", "UY", "UZ"))
    parser.add_argument("--scans", required=True, help="the other shown scans, comma-separated")
    parser.add_argument("--row", type=float, metavar="V_MM", help="the section along u at v = V_MM (default: through the pick)")
    parser.add_argument("--col", type=float, metavar="U_MM", help="the section along v at u = U_MM instead")
    parser.add_argument("--band", type=float, default=SECTION_BAND_MM,
                   help=f"the section's points: within this of its line (mm, default {SECTION_BAND_MM:g})")
    parser.add_argument("--smooth", type=float, default=SMOOTH_MM,
                   help=f"window of the section's moving median (mm, default {SMOOTH_MM:g})")
    parser.add_argument("--k", type=int, default=100, help="height magnification of the zoomed picture (default 100)")
    parser.add_argument("--cube", type=float, default=CUBE_MM, help=f"side of the cube read around the pick (mm, default {CUBE_MM:g})")
    parser.add_argument("--screen", action="store_true",
                   help="read only scans whose display points lie on the face; uncached display points are "
                        "computed without saving them")
    parser.add_argument("--no-blocks", action="store_true", help="read the whole clouds even where a block cache exists")
    parser.add_argument("--out", required=True)
    return parser


def run_face_gap(args) -> int:
    """Compare a picked face across scans and publish its plots and measurements."""
    scans = [scan_id.strip() for scan_id in args.scans.split(",") if scan_id.strip()]
    try:
        with capture_reads() as reads:
            scan_ids = [scan.id for scan in load_scans(Path(args.project_dir)).scans]
            cache = CropCache(use_blocks=not args.no_blocks, exact_blocks=True)  # reads only: not even a hash memo
            display = None
            if args.screen:
                display = _display_points(Path(args.project_dir), scans)
            started = time.perf_counter()
            regions = RegionOptions(cube_mm=args.cube, display=display)
            max_cube_mm = max(args.cube, MAX_CUBE_MM) if args.cube == CUBE_MM else args.cube
            seed = FaceSeed(args.scan, args.at, args.view_dir, args.view_up)
            face, gaps, details = face_gap_project(args.project_dir, seed, scans, cache=cache,
                                                options=FaceGapOptions(regions, max_cube_mm))
        elapsed_seconds = time.perf_counter() - started
        colours = {scan_id: scan_colour(scan_id, scan_ids) for scan_id in gaps}
        along, at = ("v", args.col) if args.col is not None else ("u", args.row)
        compared = (scan_id for scan_id, gap in gaps.items() if scan_id != args.scan and "median_um" in gap.summary)
        files = save_pictures(face, gaps.values(), args.out, project=args.project_dir, colours=colours,
                              along=along, at_mm=at, band_mm=args.band, smooth_mm=args.smooth, k=args.k,
                              inputs=record_inputs(args.project_dir, reads), stem=f"face_{args.scan}_{'_'.join(compared)}")
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"the face (seed: {face.scan}'s pick, {face.n_points:,} points, mad {face.mad_um:.0f} µm): "
          f"{len(face.bins_i):,} bins; {datum_words(face)}; n {np.round(face.n, 3).tolist()}"
          + ("  (the seed's pick goes beyond the range read)" if face.beyond else ""))
    print("each scan: d = its height minus the median of the other scans' in each bin")
    for scan_id, gap in gaps.items():
        summary = gap.summary
        if "median_um" in summary:
            print(f"  {scan_id}: median {summary['median_um']:+.0f} µm {summary['words']}, {summary['n_bins']} bins, "
                  f"spread {summary['spread_um']:.0f} µm, tilt {summary.get('tilt_urad', float('nan')):.0f} µrad, "
                  f"predicted 1σ {summary.get('sigma_um', float('nan')):.0f} "
                  f"(with surface error {summary.get('sigma_with_surface_um', float('nan')):.0f}) µm, "
                  f"{summary.get('times_sigma', float('nan')):.1f}σ; "
                  f"{summary['points']} points" + ("  few bins" if summary["few_bins"] else ""))
            for other_scan, comparison in summary.get("pairs", {}).items():
                print(f"      vs {other_scan}: {comparison['median_um']:+.0f} µm in {comparison['n_bins']} common bins, 1σ "
                      f"{comparison.get('sigma_with_surface_um', float('nan')):.0f} µm (with surface error)")
        else:
            print(f"  {scan_id}: {summary.get('note', '')}")
    for scan_id, reason in details["skipped"].items():
        print(f"  {scan_id}: left out ({reason})")
    picks = details.get("regions", {})
    if len(face.owners) > 1:
        print(f"range: the union of the picks of {', '.join(picks)} ({len(face.bins_i):,} bins)")
    for scan_id, region in picks.items():
        if region:
            print(f"  {scan_id}'s pick: {region['bins']:,} bins, {region['points']:,} points, mad {region['mad_um']:.0f} µm")
    for scan_id, reason in details.get("refused", {}).items():
        print(f"  {scan_id}'s pick not used: {reason}")
    read = details["read"]
    skipped_display = [f"{scan_id} {count}" for scan_id, count in details["screen"].items() if scan_id not in read]
    print(f"{elapsed_seconds:.1f} s; read " + ", ".join(f"{scan_id} ({mode})" for scan_id, mode in read.items())
          + (f"; not read (display points on the face: {', '.join(skipped_display)})" if skipped_display else "")
          + f"; {details['crop_points']:,} points held ({details['crop_bytes'] / 1e6:.0f} MB)")
    print("  " + ", ".join(f"{step} {seconds:.1f} s" for step, seconds in details["seconds"].items()))
    for path in files:
        print(f"wrote {path}")
    return 0


def build_evaluate_faces_parser() -> argparse.ArgumentParser:
    """Accept the saved-plane evaluation and surface-error estimation options."""
    parser = argparse.ArgumentParser(
        prog="cloudet evaluate-faces",
        description=(
            "Every pair of fitted faces (planes saved in Mark): the 1σ of "
            "their relative position along the normal, from the saved registration, "
            "split into scan connection, plane fit (face error, not reduced "
            "by the number of points) and the photogrammetry's share. Read only."
        ),
    )
    parser.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    parser.add_argument("--phase", default="register", choices=("register",), help="review saved Mark planes")
    parser.add_argument("--limit-um", type=float, default=100.0, help="pairs above this are listed (default 100)")
    parser.add_argument("--face-sigma-mm", "--delta-mm", type=float, default=None, help="surface error per face (1σ)")
    parser.add_argument("--json", metavar="FILE", default=None, help="write every face and pair to FILE")
    parser.add_argument("--top", type=int, default=20, help="pairs listed (worst first; default 20)")
    surface_error = parser.add_argument_group("measuring surface error (--estimate-delta)")
    surface_error.add_argument("--estimate-delta", action="store_true",
                   help="measure surface error instead: from faces seen by 2+ scans (their gaps after the registration) and "
                        "from the regions of faces seen by one scan")
    surface_error.add_argument("--max-angle-deg", type=float, default=1.0, help="same face in two scans: normals within (default 1)")
    surface_error.add_argument("--max-gap-mm", type=float, default=2.0, help="same face in two scans: gap within (default 2)")
    surface_error.add_argument("--grid", type=int, default=3, help="regions per side of a face (default 3)")
    return parser


def _run_estimate_delta(args) -> int:
    try:
        with (capture_reads() if args.json else nullcontext()) as reads:
            estimate = estimate_delta(args.project_dir, max_angle_deg=args.max_angle_deg,
                                      max_gap_mm=args.max_gap_mm, grid=args.grid)
        if args.json:
            write_export(args.json, "face_surface_error", estimate.surface_error_payload(), project=args.project_dir,
                         inputs=record_inputs(args.project_dir, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if estimate.multi_delta_um is None:
        print("faces in 2+ scans: no face matched in another scan")
    else:
        print(f"faces in 2+ scans: {len(estimate.pairs)} pairs; surface error {estimate.multi_delta_um:.0f} um "
              f"(1σ {estimate.multi_sigma_um:.0f} um)")
        for pair in sorted(estimate.pairs, key=lambda pair: -abs(pair.gap_um))[: args.top]:
            print(f"  {pair.a:28s} {pair.b:28s} gap {pair.gap_um:+7.0f} um  pose + noise {pair.v0_um:5.0f} um")
    single_scan_regions = [region for region in estimate.regions if region.single_scan]
    single = "none" if estimate.single_delta_um is None else f"{estimate.single_delta_um:.0f} um"
    every = "none" if estimate.all_regions_delta_um is None else f"{estimate.all_regions_delta_um:.0f} um"
    print(f"faces in one scan: {len(single_scan_regions)} faces, {args.grid}×{args.grid} regions; surface error {single} "
          f"(every face's regions: {every})")
    for region in sorted(single_scan_regions, key=lambda region: -region.delta_um)[: args.top]:
        print(f"  {region.face:28s} {region.n_regions} regions  scatter {region.scatter_um:5.0f} um  "
              f"noise {region.noise_um:4.0f} um  surface error {region.delta_um:5.0f} um")
    for note in estimate.notes:
        print(f"  note: {note}")
    if args.json:
        print(f"wrote {args.json}")
    return 0


def run_evaluate_faces(args) -> int:
    """Report the uncertainty between saved fitted planes."""
    if args.estimate_delta:
        return _run_estimate_delta(args)
    try:
        with (capture_reads() if args.json else nullcontext()) as reads:
            result = evaluate_faces(args.project_dir, limit_um=args.limit_um, face_sigma_mm=args.face_sigma_mm)
        if args.json:
            write_export(args.json, "face_evaluation", result.face_review_payload(), project=args.project_dir,
                         inputs=record_inputs(args.project_dir, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    over = result.over_limit()
    print(f"{len(result.planes)} faces ({args.phase}), {len(result.pairs)} pairs; surface error {result.face_sigma_mm:g} mm; "
          f"photogrammetry {'split out' if result.photogrammetry else 'not used'}; "
          f"{len(over)} pair(s) above {result.limit_um:g} um")
    print(f"  {'face A':28s} {'face B':28s} {'1σ um':>7s} {'scans':>7s} {'fit':>6s} {'photo':>6s}  dominant")
    for pair in sorted(result.pairs, key=lambda pair: -pair.sigma_um)[: args.top]:
        photo = "" if pair.photo_um is None else f"{pair.photo_um:6.0f}"
        print(f"  {pair.a:28s} {pair.b:28s} {pair.sigma_um:7.0f} {pair.pose_um:7.0f} {pair.fit_um:6.0f} "
              f"{photo:>6s}  {pair.dominant}")
    for note in result.notes:
        print(f"  note: {note}")
    if args.json:
        print(f"wrote {args.json}")
    return 0


def build_objects_parser() -> argparse.ArgumentParser:
    """Describe the read-only Objects report."""
    parser = argparse.ArgumentParser(prog="cloudet objects", description="Show a project's objects, faces and sources.")
    parser.add_argument("project")
    parser.add_argument("--photogrammetry", metavar="CSV", default=None,
                        help="use this table instead of the project's photogrammetry record")
    return parser


def run_objects(args) -> int:
    """Show objects, sources and the status of solution inputs."""

    try:
        inputs = object_report_inputs(args.project, photo_csv=args.photogrammetry)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(format_object_report(inputs))
    return 0
