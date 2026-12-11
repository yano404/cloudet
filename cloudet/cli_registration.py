"""Command-line entry points for registration, overlap inspection and exclusions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from cloudet.data.registration_files import transforms_path
from cloudet.data.formats import TRANSFORMS, load_payload
from cloudet.data.exports import write_export
from cloudet.data.files import capture_reads
from cloudet.data.records import record_inputs


def build_register_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet register",
        description=(
            "Register the scans of a multi-scan project: ICP between every "
            "overlapping pair (cached in registration/edges/), then the joint "
            "adjustment with the markers. Writes registration/transforms.json "
            "and covariance.npz. Settings: 'registration' in settings.json."
        ),
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    p.add_argument("--force", action="store_true", help="recompute every ICP edge")
    p.add_argument(
        "--adjust-only",
        action="store_true",
        help="adjust with the cached edges (no ICP)",
    )
    p.add_argument(
        "--report",
        metavar="FILE",
        default=None,
        help=("write a report of the saved registration to FILE (text) and FILE with .json. "
              "Alone it computes nothing (it says so, and warns when the saved ICP edges no longer "
              "match the clouds or the ICP settings); with --adjust-only / --force it reports after them"),
    )
    k = p.add_argument_group(
        "kinds of observation",
        "leave a kind out of this run (settings.json unchanged; recorded in transforms.json)",
    )
    for kind, what in (("cones", "the cones (and other non-sticker markers)"), ("stickers", "the stickers"),
                       ("edges", "the ICP edges"), ("photogrammetry", "the photogrammetry points")):
        k.add_argument(f"--no-{kind}", action="store_true", help=f"adjust without {what}")
    k.add_argument("--exclude-photogrammetry", metavar="OBJECTS", default=None,
                   help="leave out the photogrammetry points assigned to these objects, by name, comma-separated. "
                        "An empty list uses all objects. Recorded in transforms.json")
    k.add_argument("--exclude-edge", metavar="SCAN-SCAN", action="append", default=[],
                   help="leave this ICP overlap out of this run only (e.g. scan_13-scan_12; repeat for more). The "
                        "overlaps recorded as left out (cloudet edge-exclusions) are left out anyway. Recorded in "
                        "transforms.json")
    k.add_argument("--leave-out-undetermined", action="store_true",
                   help="when the kinds used leave some scans undetermined, adjust without them "
                        "(they get no transform); otherwise they are listed and nothing is written")
    p.add_argument("--reference", metavar="SCAN|photogrammetry", default=None,
                   help="the reference for this run: a scan (held fixed) or 'photogrammetry' (no scan fixed; the "
                        "photogrammetry frame, its scale held). Default: the setting ('reference'; scans.json's "
                        "fixed scan when empty). Recorded in transforms.json")
    p.add_argument("--check", action="store_true",
                   help="the leave-one-out test, exactly: adjust the registration in use again without each "
                        "photogrammetry point and marker observation (variance components estimated again) and "
                        "list the suspect ones (saved with the adjustment ID; a minute or two). After an "
                        "adjustment the quick test (every weight kept) is listed anyway")
    p.add_argument("--restore-previous", action="store_true",
                   help="swap the adjustment in use and the one before the last Adjust (registration/previous/); "
                        "nothing is computed")
    g = p.add_argument_group(
        "sticker noise",
        "override the settings for this run (recorded in transforms.json, settings.json unchanged)",
    )
    for part, where in (("normal", "along the face normal"), ("tangent", "in the face")):
        g.add_argument(
            f"--hold-sticker-{part}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"variance components leave the sticker noise {where} as given (or estimate it)",
        )
        g.add_argument(
            f"--sticker-sigma-{part}",
            type=float,
            metavar="MM",
            default=None,
            help=f"a-priori sticker noise {where} (mm)",
        )
    return p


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
        write_overlap(results, args.out, inputs=record_inputs(root, reads))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print((Path(args.out) / "summary.md").read_text(encoding="utf-8"))
    return 0


def run_register(args) -> int:
    project = Path(args.project_dir)
    from cloudet.data.settings import load_settings

    if args.restore_previous:
        return _restore_registration(project, args)
    if args.exclude_edge and not (args.adjust_only or args.force):
        print("error: --exclude-edge is for an adjustment (with --adjust-only or --force); Check and --report "
              "follow the adjustment in use", file=sys.stderr)
        return 1
    if args.check and not (args.adjust_only or args.force):
        return _run_check(project)
    try:
        exclude_edges = _edge_exclusions_for_run(project, args.exclude_edge)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    params = load_settings(project).registration
    params = _register_settings(project, args, params)
    if params is None:
        return 1
    if args.report and not (args.adjust_only or args.force):
        _warn_stale_edges(project, params)
        return _write_register_report(project, params, args.report, computed=False)
    result = _adjust_for_register(project, args, params, exclude_edges)
    if result is None:
        return 1
    return _show_registration(project, args, params, result)


def _restore_registration(project, args):
    from cloudet.register.adjustment_inputs import kinds_text
    from cloudet.register.results import restore_previous

    others = [f for f, v in (("--force", args.force), ("--adjust-only", args.adjust_only), ("--report", args.report),
                             ("--leave-out-undetermined", args.leave_out_undetermined),
                             ("--reference", args.reference), ("--check", args.check),
                             ("--exclude-edge", args.exclude_edge),
                             ("--exclude-photogrammetry", args.exclude_photogrammetry is not None),
                             *((f"--no-{k}", getattr(args, f"no_{k}")) for k in ("cones", "stickers", "edges",
                                                                                 "photogrammetry"))) if v]
    if others:
        print(f"error: --restore-previous computes nothing; it does not take {', '.join(others)}", file=sys.stderr)
        return 1

    try:
        doc = restore_previous(project)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"restored the adjustment of {doc.get('created', '?')} "
          f"({kinds_text(doc)}); the one replaced is kept as previous")
    return 0


def _register_settings(project, args, params):
    """Apply command-line overrides without changing project settings."""
    from dataclasses import replace

    overrides = {
        key: value
        for key, value in (
            ("hold_sticker_normal", args.hold_sticker_normal),
            ("hold_sticker_tangent", args.hold_sticker_tangent),
            ("sticker_sigma_normal_mm", args.sticker_sigma_normal),
            ("sticker_sigma_tangent_mm", args.sticker_sigma_tangent),
        )
        if value is not None
    }
    overrides |= {f"use_{kind}": False for kind in ("cones", "stickers", "edges", "photogrammetry")
                  if getattr(args, f"no_{kind}")}
    if args.reference is not None:
        overrides["reference"] = "" if args.reference in ("", "scans.json") else args.reference
    if args.exclude_photogrammetry is not None:
        from cloudet.data.photo_exclusions import photo_object_ids

        names = [name.strip() for name in args.exclude_photogrammetry.split(",") if name.strip()]
        try:
            overrides["photogrammetry_exclude"] = photo_object_ids(project, names) if names else ()
            overrides["unmapped_photogrammetry_groups"] = ()
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return None
    for key in ("sticker_sigma_normal_mm", "sticker_sigma_tangent_mm"):
        if key in overrides and not overrides[key] > 0:
            print(f"error: {key} must be positive", file=sys.stderr)
            return None
    params = replace(params, **overrides)
    if not params.variance_components and {"hold_sticker_normal", "hold_sticker_tangent"} & overrides.keys():
        print("warning: variance components are off; holding the sticker noise changes nothing", file=sys.stderr)
    return params


def _adjust_for_register(project, args, params, exclude_edges):
    from cloudet.register.adjustment_inputs import kinds_text, observation_kinds
    from cloudet.register.adjustment_types import UndeterminedScans
    from cloudet.register.overlaps import compute_edges
    from cloudet.register.results import adjust_project

    try:
        if args.adjust_only:
            _warn_stale_edges(project, params)
        else:
            compute_edges(
                project,
                params,
                force=args.force,
                progress=lambda msg, frac: print(f"[{frac:4.0%}] {msg}", flush=True),
            )
        try:
            res = adjust_project(project, params, exclude_edges=exclude_edges)
        except UndeterminedScans as e:
            if not args.leave_out_undetermined:
                print(f"error: with these kinds of observation ({kinds_text({'used_observations': observation_kinds(params)})}) "
                      f"the positions of {', '.join(e.scans)} are not determined; nothing was written. "
                      "--leave-out-undetermined adjusts without them.", file=sys.stderr)
                return None
            print(f"leaving out {', '.join(e.scans)} (not determined by these kinds of observation)")
            res = adjust_project(project, params, exclude=e.scans, exclude_edges=exclude_edges)
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return None
    return res


def _show_registration(project, args, params, res):
    import numpy as np

    from cloudet.register.adjustment_inputs import kinds_text, observation_kinds
    from cloudet.data.registration_files import load_registration
    from cloudet.register.adjustment_inputs import reference_text

    print(f"  reference: {reference_text(params.reference)}")
    print(f"  observations: {kinds_text({'used_observations': observation_kinds(params)})}"
          + (f"; left out (no transform): {', '.join(res.excluded)}" if res.excluded else ""))
    for (a, b), (ok, why) in res.edge_status.items():
        print(f"  edge {a} -> {b}: {'used' if ok else 'not used (' + why + ')'}")
    adj = res.adjustment
    for name, c in adj.classes.items():
        print(f"  {name:16s} n={c.count:4d} variance factor {c.variance_factor:8.3f}")
    for sid, d in adj.scans.items():
        tag = "fixed" if d.fixed else (
            f"|d|={float(np.linalg.norm(d.displacement)):.3f} mm  "
            f"std<={d.translation_std_max_mm * 1e3:.1f} um, {d.rotation_std_max_rad * 1e6:.1f} urad"
        )
        print(f"  {sid:10s} {tag}")
    ph = adj.photogrammetry
    if ph is not None and ph.covariance.size:
        sd = "held" if ph.scale_std is None else f"±{ph.scale_std * 1e6:.0f} ppm"
        print(f"  photogrammetry: {len(ph.residuals)} points, scale {ph.similarity.scale:.6f} ({sd}), "
              f"rotation ±{ph.rotation_std_rad * 1e6:.0f} urad, translation ±{ph.translation_std_mm * 1e3:.0f} um")
    elif ph is not None:
        print(f"  photogrammetry: none of its {len(ph.unused)} matched points is on a sticker a scan observes")
    if res.saved_solution_id is not None:
        print(f"warning: the adjustment did not converge; saved solution {res.saved_solution_id}. "
              "The solution in use by Measure is unchanged.", file=sys.stderr)
        return 1
    print(f"wrote {transforms_path(project)}")
    _print_suspects(load_registration(project) or {}, all_kinds=False)
    if args.check:
        code = _run_check(project)
        if code:
            return code
    if args.report:
        return _write_register_report(project, params, args.report)
    return 0


def _edge_exclusions_for_run(project: Path, pairs: list[str]) -> list:
    """The project's recorded overlaps left out, and those of ``--exclude-edge`` for this run (pairs of scans of
    scans.json; one recorded already is not repeated)."""
    from cloudet.data.overlap_exclusions import load_edge_exclusions, parse_pair, temporary_exclusions
    from cloudet.data.scans import load_scans

    recorded = load_edge_exclusions(project)
    if not pairs:
        return recorded
    scans = load_scans(project)
    known = {s.id for s in scans.scans} if scans is not None else None
    have = {e.pair for e in recorded}
    extra = [e for e in temporary_exclusions(parse_pair(t, known) for t in pairs) if e.pair not in have]
    _warn_no_edge(project, scans, [e.pair for e in extra])
    return [*recorded, *extra]


def _warn_no_edge(project: Path, scans, pairs) -> None:
    """Say on stderr when a pair to leave out has no ICP edge in the cache (it then changes nothing)."""
    from cloudet.data.overlap_exclusions import pair_text
    from cloudet.register.overlaps import load_edges

    edges = load_edges(project, scans)
    there = {frozenset(p) for p in (edges.records if edges else {})}
    for p in pairs:
        if p not in there:
            print(f"warning: no ICP edge between {pair_text(p)} is computed: leaving it out changes nothing now",
                  file=sys.stderr)


def build_edge_exclusions_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cloudet edge-exclusions",
        description="The ICP overlaps left out of the adjustment by a decision, with why and when "
                    "(registration/excluded_edges.json). Adjust, Check and `cloudet register` leave them out; "
                    "computing the ICP again does not bring them back. Changes apply at the next Adjust.",
    )
    p.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="the overlaps left out, and whether the adjustment in use left them out")
    a = sub.add_parser("add", help="record an overlap as left out")
    a.add_argument("pair", metavar="SCAN-SCAN", help="the two scans, e.g. scan_13-scan_12")
    a.add_argument("--reason", required=True, help="why it is left out (required)")
    a.add_argument("--date", default=None, help="the day it was decided (YYYY-MM-DD; default today)")
    r = sub.add_parser("remove", help="use an overlap again (take it out of the record)")
    r.add_argument("pair", metavar="SCAN-SCAN", help="the two scans, e.g. scan_13-scan_12")
    return p


def run_edge_exclusions(args) -> int:
    project = Path(args.project_dir)
    from datetime import date as _date

    from cloudet.data.overlap_exclusions import (
        add_edge_exclusion,
        exclusions_path,
        load_edge_exclusions,
        pair_text,
        parse_pair,
        remove_edge_exclusion,
    )
    from cloudet.register.adjustment_inputs import edge_exclusions_in_use
    from cloudet.data.scans import load_scans

    try:
        scans = load_scans(project)
        if scans is None:
            print(f"error: no scans.json in {project}", file=sys.stderr)
            return 1
        known = {s.id for s in scans.scans}
        if args.action == "list":
            cur = load_edge_exclusions(project)
            used = edge_exclusions_in_use(project)
            in_use = {e.pair for e in used} if used is not None else None
            if not cur:
                print("no overlap is recorded as left out")
            for e in cur:
                mark = "" if in_use is None else ("" if e.pair in in_use else "  (the adjustment in use still uses it)")
                print(f"{pair_text(e.pair)}  {e.date or '?'}  {e.reason}{mark}")
            for e in (used or []):
                if e.pair not in {x.pair for x in cur}:
                    print(f"{pair_text(e.pair)}  left out by the adjustment in use ({e.reason}), not recorded")
            return 0
        a, b = parse_pair(args.pair, known)
        if args.action == "add":
            if args.date is not None:
                _date.fromisoformat(args.date)
            e = add_edge_exclusion(project, a, b, args.reason, date=args.date)
            _warn_no_edge(project, scans, [e.pair])
            print(f"recorded {pair_text(e.pair)} as left out ({e.date}: {e.reason}) in {exclusions_path(project)}; "
                  "it applies at the next Adjust")
        else:
            e = remove_edge_exclusion(project, a, b)
            print(f"{pair_text(e.pair)} is used again (was: {e.reason}); it applies at the next Adjust")
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _run_check(project: Path) -> int:
    """The exact leave-one-out check of the registration in use, saved and listed."""
    from cloudet.data.settings import load_settings
    from cloudet.data.registration_files import load_registration
    from cloudet.data.checks import leave_one_out_path
    from cloudet.register.loo import leave_one_out
    from cloudet.register.tables import with_exact

    try:
        doc = load_registration(project)
        if doc is None:
            print(f"error: no registration in {project} (adjust first)", file=sys.stderr)
            return 1
        last = [-1.0]

        def progress(msg, frac):
            if frac - last[0] >= 0.1 or frac >= 1.0:
                last[0] = frac
                print(f"[{frac:4.0%}] {msg}", flush=True)

        res = leave_one_out(project, load_settings(project).registration, progress=progress)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("  exact check (each observation left out, adjusted again):")
    _print_suspects(with_exact(doc, res), all_kinds=True)
    print(f"wrote {leave_one_out_path(project, res['adjustment_id'])}")
    return 0


def _print_suspects(doc: dict, *, all_kinds: bool) -> None:
    """The leave-one-out test of the registration ``doc``: a summary per kind and the suspect
    observations, most suspect first (photogrammetry points and ICP edges; with ``all_kinds`` also cones
    and stickers)."""
    from cloudet.register.tables import LEVEL_WORDS, test_counts

    counts = test_counts(doc)
    kinds = ("photogrammetry", "cones", "stickers", "edges") if all_kinds else ("photogrammetry", "edges")
    rows = []
    for p in (doc.get("photogrammetry") or {}).get("points", []):
        rows.append(("photogrammetry", f"{p['name']} (sticker {p['marker']})", p.get("test")))
    for e in doc.get("edges", []):
        if e.get("used"):
            rows.append(("edges", f"{e['source']}–{e['target']}", e.get("test")))
    if all_kinds:
        for o in doc.get("observations", []):
            kind = "stickers" if o.get("kind") == "sticker" else "cones"
            rows.append((kind, f"{o['scan']} / {o['marker']}", o.get("test")))
    for kind in kinds:
        c = counts[kind]
        if not c["tested"]:
            continue
        n = c["strong"] + c["suspect"]
        how = "" if all_kinds else " (quick: every weight kept; --check for the exact test)"
        print(f"  leave-one-out, {kind}: {n} suspect ({c['strong']} strongly) of {c['tested']} tested{how}")
        bad = sorted((r for r in rows if r[0] == kind and r[2] and r[2]["level"] != "ok"),
                     key=lambda r: -r[2]["chi2"])
        for _k, what, t in bad:
            print(f"    {LEVEL_WORDS[t['level']]:17s} {what}: chi2 {t['chi2']:.1f} ({t['dof']} dof), p {t['p']:.2g}")


def _warn_stale_edges(project: Path, params) -> None:
    """Say on stderr when the saved ICP edges no longer match the clouds or the ICP settings, or
    pairs are left to compute (a cancelled run): when ``compute_edges`` would compute anything."""
    from cloudet.register.overlap_cache import edge_freshness

    try:
        f = edge_freshness(project, params)
    except (OSError, ValueError) as e:
        print(f"warning: could not check whether the saved ICP edges are up to date ({e})", file=sys.stderr)
        return
    if not f.computed:
        print(f"warning: no ICP edges are saved; compute them with `cloudet register {project}`", file=sys.stderr)
        return
    if not f.stale:
        return
    why = []
    if f.params_changed:
        why.append("the ICP settings changed since")
    elif f.stale_scans and f.legacy_unverified:
        why.append(f"the clouds of {', '.join(f.stale_scans)} cannot be checked: the edges were saved in the "
                   "older form, by a path the clouds are not at now (the project was moved)")
    elif f.stale_scans:
        why.append(f"the clouds of {', '.join(f.stale_scans)} changed since")
    if f.missing_pairs:
        why.append(f"{len(f.missing_pairs)} pair(s) were never computed (a cancelled run?)")
    print(f"warning: the saved ICP edges are stale ({'; '.join(why)}); compute them again and adjust "
          f"with `cloudet register {project}`", file=sys.stderr)


def _write_register_report(project: Path, params, path: str, *, computed: bool = True) -> int:
    from cloudet.register.report import format_report, registration_report

    try:
        with capture_reads() as reads:
            rep = registration_report(project, params)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = Path(path)
    out.write_text(format_report(rep), encoding="utf-8")
    body = json.loads(json.dumps(rep, default=float))
    write_export(out.with_suffix(".json"), "registration_report", body, inputs=record_inputs(project, reads))
    if not computed:
        print(f"nothing was computed: the report of the saved registration "
              f"(transforms.json of {rep.get('transforms_created', '?')})")
    print(f"wrote {out} and {out.with_suffix('.json')}")
    return 0
