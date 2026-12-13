"""Command-line review of registered scans and saved Mark planes.

Load the numerical comparison and plotting modules only for the selected review operation.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from cloudet.core.se3 import transform_rows
from cloudet.data.exports import write_export
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs
from cloudet.data.formats import TRANSFORMS, load_payload
from cloudet.data.registration_files import transforms_path


def build_check_overlap_parser() -> argparse.ArgumentParser:
    """Surface differences where two registered scans overlap (read only)."""

    p = argparse.ArgumentParser(
        prog="cloudet check-overlap",
        description="Where two registered scans overlap: their surfaces' differences per block_mm cube (µm) "
                    "against the predicted 1σ from the pose covariance, the tilt between them, and the ratio. "
                    "Reads the clouds, transforms.json and covariance.npz; writes only into --out.")
    p.add_argument("project_dir")
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="a pair of scan ids")
    p.add_argument("--all-edges", action="store_true", help="every saved ICP edge (accepted or not)")
    p.add_argument("--out", required=True, metavar="DIR", help="json and csv per pair, summary.md")
    return p


def run_check_overlap(args) -> int:
    from cloudet.register.overlap_analysis import check_overlap, write_overlap

    root = Path(args.project_dir)
    pairs = [tuple(x) for x in args.pair]
    edge_info = {}
    try:
        with capture_reads() as reads:
            reg = load_payload(transforms_path(root), TRANSFORMS)
            for e in reg.get("edges") or []:
                edge_info[(e["source"], e["target"])] = e
            if args.all_edges:
                from cloudet.register.overlaps import load_edges
                from cloudet.data.scans import load_scans

                edges = load_edges(root, load_scans(root))
                if edges is None or not edges.records:
                    print("no ICP edges are saved")
                else:
                    pairs += [p_ for p_ in edges.records if p_ not in pairs]
            if not pairs:
                print("nothing to check: give --pair A B or --all-edges")
                return 0 if args.all_edges else 2
            clouds: dict = {}
            results = []
            for a, b in pairs:
                r = check_overlap(root, a, b, clouds=clouds)
                e = edge_info.get((a, b)) or edge_info.get((b, a))
                if e:
                    r.summary["edge"] = {k: e[k] for k in ("used", "reason", "chi2", "dof") if k in e}
                results.append(r)
                for s in [s for s in clouds if s not in {x for pr in pairs[len(results):] for x in pr}]:
                    del clouds[s]  # keep only the clouds still needed
        write_overlap(results, args.out, project=root, inputs=record_inputs(root, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print((Path(args.out) / "summary.md").read_text(encoding="utf-8"))
    return 0


def _display_points(root: Path, scans) -> dict:
    """Sample scans with fixed display limits for command-line face screening."""
    import numpy as np

    from cloudet.data.settings import CLI_DISPLAY_SETTINGS
    from cloudet.data.scan_projects import scan_display_xyz
    from cloudet.data.pose_files import load_pose_covariance
    from cloudet.data.scans import load_scans

    view = CLI_DISPLAY_SETTINGS
    T = load_pose_covariance(root).transforms
    by_id = {s.id: s for s in load_scans(root).scans}
    out = {}
    for sid in scans:
        if sid not in T or sid not in by_id:
            continue
        xyz = scan_display_xyz(root, by_id[sid], voxel_size=view.display_voxel_size_mm, max_points=view.display_max_points,
                               backend=view.display_downsample_backend, cache=False)
        if len(xyz) > view.overlay_max_points:
            xyz = xyz[np.sort(np.random.default_rng(0).choice(len(xyz), size=view.overlay_max_points, replace=False))]
        out[sid] = transform_rows(T[sid], xyz)
    return out


def build_face_gap_parser() -> argparse.ArgumentParser:
    """A picked face and the shown scans' surfaces against it, as Register's Review dock shows them."""
    from cloudet.core.surface_sections import SECTION_BAND_MM, SECTION_SMOOTH_MM as SMOOTH_MM
    from cloudet.surfaces.constants import GAP_CUBE_MM as CUBE_MM

    p = argparse.ArgumentParser(
        prog="cloudet face-gap",
        description="Mark's pick on scan S's source points at a place of the registered frame (not saved); every "
                    "scan's points on the face (S's too) and their heights from its plane (µm; + = nearer the camera); "
                    "per other scan, the median of its gaps to S in the same 5 mm bins, spread, tilt and predicted 1σ; "
                    "pictures (the points with heights × k, the projection with the section's band and every scan's "
                    "points near the section's line) and json. Reads only.")
    p.add_argument("project_dir")
    p.add_argument("--scan", required=True, help="S: the scan picked")
    p.add_argument("--at", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"), help="the pick (registered, mm)")
    p.add_argument("--view-dir", nargs=3, type=float, required=True, metavar=("DX", "DY", "DZ"),
                   help="the camera's viewing direction (camera → scene)")
    p.add_argument("--view-up", nargs=3, type=float, default=[0.0, 0.0, 1.0], metavar=("UX", "UY", "UZ"))
    p.add_argument("--scans", required=True, help="the other shown scans, comma-separated")
    p.add_argument("--row", type=float, metavar="V_MM", help="the section along u at v = V_MM (default: through the pick)")
    p.add_argument("--col", type=float, metavar="U_MM", help="the section along v at u = U_MM instead")
    p.add_argument("--band", type=float, default=SECTION_BAND_MM,
                   help=f"the section's points: within this of its line (mm, default {SECTION_BAND_MM:g})")
    p.add_argument("--smooth", type=float, default=SMOOTH_MM,
                   help=f"window of the section's moving median (mm, default {SMOOTH_MM:g})")
    p.add_argument("--k", type=int, default=100, help="height magnification of the zoomed picture (default 100)")
    p.add_argument("--cube", type=float, default=CUBE_MM, help=f"side of the cube read around the pick (mm, default {CUBE_MM:g})")
    p.add_argument("--screen", action="store_true",
                   help="read only scans whose display points lie on the face; uncached display points are "
                        "computed without saving them")
    p.add_argument("--no-blocks", action="store_true", help="read the whole clouds even where a block cache exists")
    p.add_argument("--out", required=True)
    return p


def run_face_gap(args) -> int:
    import time

    import numpy as np
    from cloudet.data.scan_colours import scan_colour
    from cloudet.surfaces.constants import GAP_CUBE_MM as CUBE_MM, GAP_MAX_CUBE_MM as MAX_CUBE_MM
    from cloudet.surfaces.face_crops import CropCache
    from cloudet.surfaces.face_collection import FaceSeed, RegionOptions
    from cloudet.register.face_gap import FaceGapOptions, face_gap_project
    from cloudet.register.face_plot import save_pictures
    from cloudet.surfaces.face_sampling import datum_words

    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    try:
        from cloudet.data.scans import load_scans

        with capture_reads() as reads:
            ids = [s.id for s in load_scans(Path(args.project_dir)).scans]
            cache = CropCache(use_blocks=not args.no_blocks)  # reads only: not even a hash memo
            display = None
            if args.screen:
                display = _display_points(Path(args.project_dir), scans)
            t0 = time.perf_counter()
            regions = RegionOptions(cube_mm=args.cube, display=display)
            max_cube_mm = max(args.cube, MAX_CUBE_MM) if args.cube == CUBE_MM else args.cube
            seed = FaceSeed(args.scan, args.at, args.view_dir, args.view_up)
            face, gaps, info = face_gap_project(args.project_dir, seed, scans, cache=cache,
                                                options=FaceGapOptions(regions, max_cube_mm))
        dt = time.perf_counter() - t0
        colours = {s: scan_colour(s, ids) for s in gaps}
        along, at = ("v", args.col) if args.col is not None else ("u", args.row)
        files = save_pictures(face, gaps.values(), args.out, project=args.project_dir, colours=colours, along=along, at_mm=at, band_mm=args.band,
                              smooth_mm=args.smooth, k=args.k, inputs=record_inputs(args.project_dir, reads),
                              stem=f"face_{args.scan}_{'_'.join(s for s, g in gaps.items() if s != args.scan and 'median_um' in g.summary)}")
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"the face (seed: {face.scan}'s pick, {face.n_points:,} points, mad {face.mad_um:.0f} µm): "
          f"{len(face.bins_i):,} bins; {datum_words(face)}; n {np.round(face.n, 3).tolist()}"
          + ("  (the seed's pick goes beyond the range read)" if face.beyond else ""))
    print("each scan: d = its height minus the median of the other scans' in each bin")
    for s, g in gaps.items():
        m = g.summary
        if "median_um" in m:
            print(f"  {s}: median {m['median_um']:+.0f} µm {m['words']}, {m['n_bins']} bins, spread {m['spread_um']:.0f} µm, "
                  f"tilt {m.get('tilt_urad', float('nan')):.0f} µrad, predicted 1σ {m.get('sigma_um', float('nan')):.0f} "
                  f"(with surface error {m.get('sigma_with_surface_um', float('nan')):.0f}) µm, {m.get('times_sigma', float('nan')):.1f}σ; "
                  f"{m['points']} points" + ("  few bins" if m["few_bins"] else ""))
            for t, q in m.get("pairs", {}).items():
                print(f"      vs {t}: {q['median_um']:+.0f} µm in {q['n_bins']} common bins, 1σ "
                      f"{q.get('sigma_with_surface_um', float('nan')):.0f} µm (with surface error)")
        else:
            print(f"  {s}: {m.get('note', '')}")
    for s, why in info["skipped"].items():
        print(f"  {s}: left out ({why})")
    picks = info.get("regions", {})
    if len(face.owners) > 1:
        print(f"range: the union of the picks of {', '.join(picks)} ({len(face.bins_i):,} bins)")
    for s, r in picks.items():
        if r:
            print(f"  {s}'s pick: {r['bins']:,} bins, {r['points']:,} points, mad {r['mad_um']:.0f} µm")
    for s, why in info.get("refused", {}).items():
        print(f"  {s}'s pick not used: {why}")
    print(f"{dt:.1f} s; read " + ", ".join(f"{k} ({v})" for k, v in info["read"].items())
          + ("; not read (display points on the face: " + ", ".join(f"{k} {n}" for k, n in info["screen"].items()
                                                                     if k not in info["read"]) + ")"
             if any(k not in info["read"] for k in info["screen"]) else "")
          + f"; {info['crop_points']:,} points held ({info['crop_bytes'] / 1e6:.0f} MB)")
    print("  " + ", ".join(f"{k} {v:.1f} s" for k, v in info["seconds"].items()))
    for f in files:
        print(f"wrote {f}")
    return 0


def build_evaluate_faces_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet evaluate-faces",
        description=(
            "Every pair of fitted faces (planes saved in Mark): the 1σ of "
            "their relative position along the normal, from the saved registration, "
            "split into scan connection, plane fit (face error, not reduced "
            "by the number of points) and the photogrammetry's share. Read only."
        ),
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    p.add_argument("--phase", default="register", choices=("register",), help="review saved Mark planes")
    p.add_argument("--limit-um", type=float, default=100.0, help="pairs above this are listed (default 100)")
    p.add_argument("--face-sigma-mm", "--delta-mm", type=float, default=None, help="surface error per face (1σ)")
    p.add_argument("--json", metavar="FILE", default=None, help="write every face and pair to FILE")
    p.add_argument("--top", type=int, default=20, help="pairs listed (worst first; default 20)")
    d = p.add_argument_group("measuring surface error (--estimate-delta)")
    d.add_argument("--estimate-delta", action="store_true",
                   help="measure surface error instead: from faces seen by 2+ scans (their gaps after the registration) and "
                        "from the regions of faces seen by one scan")
    d.add_argument("--max-angle-deg", type=float, default=1.0, help="same face in two scans: normals within (default 1)")
    d.add_argument("--max-gap-mm", type=float, default=2.0, help="same face in two scans: gap within (default 2)")
    d.add_argument("--grid", type=int, default=3, help="regions per side of a face (default 3)")
    return p


def _run_estimate_delta(args) -> int:
    from cloudet.register.surface_error import estimate_delta

    try:
        with (capture_reads() if args.json else nullcontext()) as reads:
            est = estimate_delta(args.project_dir, max_angle_deg=args.max_angle_deg,
                                 max_gap_mm=args.max_gap_mm, grid=args.grid)
        if args.json:
            write_export(args.json, "face_surface_error", est.surface_error_payload(), project=args.project_dir,
                         inputs=record_inputs(args.project_dir, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if est.multi_delta_um is None:
        print("faces in 2+ scans: no face matched in another scan")
    else:
        print(f"faces in 2+ scans: {len(est.pairs)} pairs; surface error {est.multi_delta_um:.0f} um (1σ {est.multi_sigma_um:.0f} um)")
        for p in sorted(est.pairs, key=lambda p: -abs(p.gap_um))[: args.top]:
            print(f"  {p.a:28s} {p.b:28s} gap {p.gap_um:+7.0f} um  pose + noise {p.v0_um:5.0f} um")
    one = [r for r in est.regions if r.single_scan]
    single = "none" if est.single_delta_um is None else f"{est.single_delta_um:.0f} um"
    every = "none" if est.all_regions_delta_um is None else f"{est.all_regions_delta_um:.0f} um"
    print(f"faces in one scan: {len(one)} faces, {args.grid}×{args.grid} regions; surface error {single} "
          f"(every face's regions: {every})")
    for r in sorted(one, key=lambda r: -r.delta_um)[: args.top]:
        print(f"  {r.face:28s} {r.n_regions} regions  scatter {r.scatter_um:5.0f} um  noise {r.noise_um:4.0f} um  "
              f"surface error {r.delta_um:5.0f} um")
    for n in est.notes:
        print(f"  note: {n}")
    if args.json:
        print(f"wrote {args.json}")
    return 0


def run_evaluate_faces(args) -> int:
    from cloudet.register.saved_plane_review import evaluate_faces

    if args.estimate_delta:
        return _run_estimate_delta(args)
    try:
        with (capture_reads() if args.json else nullcontext()) as reads:
            res = evaluate_faces(args.project_dir, limit_um=args.limit_um,
                                 face_sigma_mm=args.face_sigma_mm)
        if args.json:
            write_export(args.json, "face_evaluation", res.face_review_payload(), project=args.project_dir,
                         inputs=record_inputs(args.project_dir, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    over = res.over_limit()
    print(f"{len(res.planes)} faces ({args.phase}), {len(res.pairs)} pairs; surface error {res.face_sigma_mm:g} mm; "
          f"photogrammetry {'split out' if res.photogrammetry else 'not used'}; "
          f"{len(over)} pair(s) above {res.limit_um:g} um")
    print(f"  {'face A':28s} {'face B':28s} {'1σ um':>7s} {'scans':>7s} {'fit':>6s} {'photo':>6s}  dominant")
    for p in sorted(res.pairs, key=lambda p: -p.sigma_um)[: args.top]:
        photo = "" if p.photo_um is None else f"{p.photo_um:6.0f}"
        print(f"  {p.a:28s} {p.b:28s} {p.sigma_um:7.0f} {p.pose_um:7.0f} {p.fit_um:6.0f} {photo:>6s}  {p.dominant}")
    for n in res.notes:
        print(f"  note: {n}")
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
    from cloudet.register.object_report_inputs import object_report_inputs
    from cloudet.register.object_report import format_object_report

    try:
        v = object_report_inputs(args.project, photo_csv=args.photogrammetry)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(format_object_report(v))
    return 0
