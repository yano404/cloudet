"""Cli review."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from cloudet.core.se3 import transform_rows
from cloudet.data.exports import write_export
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs


def _display_points(root: Path, scans) -> dict:
    """The scans' display points as the GUI holds them (registered; capped as overlays), from their caches."""
    import numpy as np

    from cloudet.data.store import load_settings
    from cloudet.data.scan_projects import scan_display_xyz
    from cloudet.data.pose_files import load_pose_covariance
    from cloudet.data.scans import load_scans

    v = load_settings(root).view
    T = load_pose_covariance(root).transforms
    by_id = {s.id: s for s in load_scans(root).scans}
    out = {}
    for sid in scans:
        if sid not in T or sid not in by_id:
            continue
        xyz = scan_display_xyz(root, by_id[sid], voxel_size=v.display_voxel_size_mm, max_points=v.display_max_points,
                               backend=v.display_downsample_backend)
        if len(xyz) > v.overlay_max_points:
            xyz = xyz[np.sort(np.random.default_rng(0).choice(len(xyz), size=v.overlay_max_points, replace=False))]
        out[sid] = transform_rows(T[sid], xyz)
    return out


def _run_face_gap(argv: list[str]) -> int:
    """A picked face and the shown scans' surfaces against it, as Register's Review dock shows them."""
    import time

    import numpy as np

    from cloudet.register.face_gap import (
        CUBE_MM,
        MAX_CUBE_MM,
        SECTION_BAND_MM,
        SMOOTH_MM,
        CropCache,
        datum_words,
        default_colour,
        face_gap_project,
        save_pictures,
    )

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
                   help="as the GUI: read only the scans whose display points lie on the face. WRITES to the project "
                        "where they are missing: a scan's display cache (its cloud read whole) and the clouds' hash "
                        "memo (scans/<id>/cache/). Not for a project that must stay untouched")
    p.add_argument("--no-blocks", action="store_true", help="read the whole clouds even where a block cache exists")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    scans = [s.strip() for s in args.scans.split(",") if s.strip()]
    try:
        from cloudet.data.scans import load_scans

        with capture_reads() as reads:
            ids = [s.id for s in load_scans(Path(args.project_dir)).scans]
            cache = CropCache(use_blocks=not args.no_blocks, read_only=True)  # reads only: not even a hash memo
            display = None
            if args.screen:
                display = _display_points(Path(args.project_dir), scans)
            t0 = time.perf_counter()
            face, gaps, info = face_gap_project(args.project_dir, args.scan, args.at, args.view_dir, args.view_up, scans,
                                                cache=cache, cube_mm=args.cube, display=display,
                                                max_cube_mm=max(args.cube, MAX_CUBE_MM) if args.cube == CUBE_MM else args.cube)
        dt = time.perf_counter() - t0
        colours = {s: default_colour(s, ids) for s in gaps}
        along, at = ("v", args.col) if args.col is not None else ("u", args.row)
        files = save_pictures(face, gaps.values(), args.out, colours=colours, along=along, at_mm=at, band_mm=args.band,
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


def _run_faces(argv: list[str]) -> int:
    """Named faces of a multi-scan project (measure/faces.json): Mark's (or Measure's) planes by name."""

    from cloudet.measure import named_faces as nf

    p = argparse.ArgumentParser(prog="cloudet faces",
                                description="Name the planes that are one face (measure/faces.json), list and check "
                                            "them, compare their planes, make the Reduce recipe of the names.")
    p.add_argument("project_dir")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="names, their planes (status, quality) and their planes' differences")
    for name in ("add", "remove"):
        q = sub.add_parser(name, help=f"{name} a plane to/from a name")
        q.add_argument("name")
        q.add_argument("scan")
        q.add_argument("group")
        q.add_argument("--phase", choices=nf.PHASES, default="register", help="Mark's planes: register (default)")
        q.add_argument("--plane", type=int, default=0, help="plane index (default 0)")
    q = sub.add_parser("rename")
    q.add_argument("old")
    q.add_argument("new")
    q = sub.add_parser("recipe", help="the version-3 Reduce recipe of the names")
    q.add_argument("--names", nargs="*")
    q.add_argument("-o", "--output", required=True)
    q = sub.add_parser("relation", help="distance and angle of two names with 1σ")
    q.add_argument("a")
    q.add_argument("b")
    q = sub.add_parser("suggest", help="planes of two scans that look like one face (nothing is named)")
    q.add_argument("--phase", choices=nf.PHASES + ("both",), default="both")
    q.add_argument("--no-overlap", action="store_true",
                   help="also one plane seen where the scans do not overlap (angle 0.5°, 1 mm)")
    args = p.parse_args(argv)
    root = Path(args.project_dir)
    try:
        with (capture_reads() if args.cmd == "recipe" else nullcontext()) as reads:
            faces = nf.load_faces(root)
        if args.cmd in ("add", "remove", "list"):
            planes = nf.current_planes(root)
        if args.cmd == "add":
            nf.save_faces(root, faces.with_member(args.name, nf.member_for(planes, args.scan, args.phase, args.group,
                                                                            args.plane)))
        elif args.cmd == "remove":
            nf.save_faces(root, faces.without_member(args.name, (args.scan, args.phase, args.group, args.plane)))
        elif args.cmd == "rename":
            nf.save_faces(root, faces.renamed(args.old, args.new))
        elif args.cmd == "recipe":
            out = Path(args.output)
            write_export(out, "face_recipe", nf.recipe_from_faces(faces, args.names), inputs=record_inputs(root, reads))
            print(f"wrote {out}")
        elif args.cmd == "list":
            checks = nf.check_faces(faces, planes)
            for name in faces.names():
                print(name)
                for c in checks[name]:
                    q = c.quality or {}
                    frac = q.get("inlier_fraction")
                    print(f"  {c.member.label:36} {c.status:8}"
                          + (f" {q['n_points']:>8,} pts  inliers {frac * 100:3.0f}%" if frac is not None else
                             (f" {q['n_points']:>8,} pts" if q else ""))
                          + (f"  mad {q['mad_um']:.0f} µm {q['status']}" if q else ""))
                for r in nf.compare_members(root, faces, name, planes):
                    flag = "  <-- over 3" if abs(r["ratio"]) > 3 else ""
                    print(f"    {r['a']} → {r['b']}: {r['diff_um']:+.0f} µm, {r['angle_deg']:.3f}°, σ {r['sigma_um']:.0f} µm, "
                          f"ratio {r['ratio']:+.2f}{flag}")
        elif args.cmd == "relation":
            from cloudet.measure.multiscan import face_relation

            r = face_relation(root, nf.recipe_from_faces(faces, [args.a, args.b]), args.a, args.b)
            def fmt(v, unit):
                return "—" if v is None else f"{v:.1f} {unit}"
            print(f"distance {args.b} from {args.a}: {r['distance_um']:.0f} µm, 1σ {fmt(r['distance_sigma_total_um'], 'µm')} "
                  f"(connection {fmt(r['distance_sigma_connection_um'], 'µm')}, fit {fmt(r['distance_sigma_fit_um'], 'µm')}, "
                  f"photogrammetry {fmt(r['distance_sigma_photogrammetry_um'], 'µm')})")
            print(f"angle {r['angle_deg']:.4f}°, 1σ {fmt(r['angle_sigma_total_deg'] and r['angle_sigma_total_deg'] * 1e3, 'mdeg')}")
            for w in r["warnings"]:
                print(f"  warning: {w}")
        elif args.cmd == "suggest":
            from cloudet.measure.multiscan import suggest_face_merges

            phases = nf.PHASES if args.phase == "both" else (args.phase,)
            kw = dict(require_overlap=False, max_angle_deg=0.5, max_gap_mm=1.0) if args.no_overlap else {}
            got = suggest_face_merges(root, phases=phases, **kw)
            print(f"{len(got)} candidate(s) (nothing is named: add the ones that are one face)")
            for s in got:
                print(f"  {s['faces'][0]} + {s['faces'][1]}: {s['angle_deg']:.3f}°, {s['gap_mm'] * 1e3:+.0f} µm, "
                      f"{s['centre_distance_mm']:.0f} mm apart, overlap {s['overlap'] * 100:.0f}%, ratio {s['ratio']:+.2f}")
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
