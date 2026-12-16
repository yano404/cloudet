"""Command-line entry points for registration, overlap inspection and exclusions."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date as _date
from pathlib import Path

import numpy as np

from cloudet.data.checks import leave_one_out_path
from cloudet.data.exports import identified_export, json_export, publish_exports
from cloudet.data.files import capture_reads
from cloudet.data.overlap_exclusions import (
    exclusions_path,
    load_edge_exclusions,
    overlap_pair_label,
    parse_pair,
    temporary_exclusions,
)
from cloudet.data.photo_exclusions import photo_object_ids
from cloudet.data.records import record_inputs
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.mark.sticker_table import unexported_stickers
from cloudet.register.adjustment_inputs import (
    edge_exclusions_in_use,
    kinds_text,
    observation_kinds,
    reference_text,
)
from cloudet.register.adjustment_types import UndeterminedScans
from cloudet.register.loo import leave_one_out
from cloudet.register.overlaps import compute_edges, edge_freshness, load_edges
from cloudet.register.report import format_report, registration_report
from cloudet.register.results import adjust_project, restore_previous
from cloudet.register.tables import LEVEL_WORDS, test_counts, with_exact
from cloudet.register.use_switch import set_overlap_use


def build_register_parser() -> argparse.ArgumentParser:
    """Accept registration inputs and select which calculations to run."""
    parser = argparse.ArgumentParser(
        prog="cloudet register",
        description=(
            "Register the scans of a multi-scan project: ICP between every "
            "overlapping pair (cached in registration/edges/), then the joint "
            "adjustment with the markers. Writes registration/transforms.json "
            "and covariance.npz. Settings: 'registration' in settings.json."
        ),
    )
    parser.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    parser.add_argument("--force", action="store_true", help="recompute every ICP edge")
    parser.add_argument(
        "--adjust-only",
        action="store_true",
        help="adjust with the cached edges (no ICP)",
    )
    parser.add_argument(
        "--report",
        metavar="FILE",
        default=None,
        help=("write a report of the saved registration to FILE (text) and FILE with .json. "
              "Alone it computes nothing (it says so, and warns when the saved ICP edges no longer "
              "match the clouds or the ICP settings); with --adjust-only / --force it reports after them"),
    )
    observations = parser.add_argument_group(
        "kinds of observation",
        "leave a kind out of this run (settings.json unchanged; recorded in transforms.json)",
    )
    for kind, what in (("cones", "the cones (and other non-sticker markers)"), ("stickers", "the stickers"),
                       ("edges", "the ICP edges"), ("photogrammetry", "the photogrammetry points")):
        observations.add_argument(f"--no-{kind}", action="store_true", help=f"adjust without {what}")
    observations.add_argument("--exclude-photogrammetry", metavar="OBJECTS", default=None,
                   help="leave out the photogrammetry points assigned to these objects, by name, comma-separated. "
                        "An empty list uses all objects. Recorded in transforms.json")
    observations.add_argument("--exclude-edge", metavar="SCAN-SCAN", action="append", default=[],
                   help="leave this ICP overlap out of this run only (e.g. scan_13-scan_12; repeat for more). The "
                        "overlaps recorded as left out (cloudet edge-exclusions) are left out anyway. Recorded in "
                        "transforms.json")
    observations.add_argument("--leave-out-undetermined", action="store_true",
                   help="when the kinds used leave some scans undetermined, adjust without them "
                        "(they get no transform); otherwise they are listed and nothing is written")
    parser.add_argument("--reference", metavar="SCAN|photogrammetry", default=None,
                   help="the reference for this run: a scan (held fixed) or 'photogrammetry' (no scan fixed; the "
                        "photogrammetry frame, its scale held). Default: the setting ('reference'; scans.json's "
                        "fixed scan when empty). Recorded in transforms.json")
    parser.add_argument("--check", action="store_true",
                   help="the leave-one-out test, exactly: adjust the registration in use again without each "
                        "photogrammetry point and marker observation (variance components estimated again) and "
                        "list the suspect ones (saved with the adjustment ID; a minute or two). After an "
                        "adjustment the quick test (every weight kept) is listed anyway")
    parser.add_argument("--restore-previous", action="store_true",
                   help="swap the adjustment in use and the one before the last Adjust (registration/previous/); "
                        "nothing is computed")
    sticker_noise = parser.add_argument_group(
        "sticker noise",
        "override the settings for this run (recorded in transforms.json, settings.json unchanged)",
    )
    for part, where in (("normal", "along the face normal"), ("tangent", "in the face")):
        sticker_noise.add_argument(
            f"--hold-sticker-{part}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"variance components leave the sticker noise {where} as given (or estimate it)",
        )
        sticker_noise.add_argument(
            f"--sticker-sigma-{part}",
            type=float,
            metavar="MM",
            default=None,
            help=f"a-priori sticker noise {where} (mm)",
        )
    return parser


def run_register(args) -> int:
    """Dispatch registration, reporting, Check or restoration from the CLI."""
    project = Path(args.project_dir)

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
        recovery_error = getattr(e, "restore_recovery_error", None)
        if recovery_error is not None:
            print(f"error: immediate recovery also failed: {recovery_error}", file=sys.stderr)
            print("Open the project for editing to recover the interrupted restoration.", file=sys.stderr)
        return 1
    print(f"restored the adjustment of {doc.get('created', '?')} "
          f"({kinds_text(doc)}); the one replaced is kept as previous")
    return 0


def _register_settings(project, args, params):
    """Apply command-line overrides without changing project settings."""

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
    print(f"  reference: {reference_text(params.reference)}")
    print(f"  observations: {kinds_text({'used_observations': observation_kinds(params)})}"
          + (f"; left out (no transform): {', '.join(res.excluded)}" if res.excluded else ""))
    for (source, target), (used, reason) in res.edge_status.items():
        print(f"  edge {source} -> {target}: {'used' if used else 'not used (' + reason + ')'}")
    adjustment = res.adjustment
    for name, stats in adjustment.classes.items():
        factor = "not estimated" if stats.variance_factor is None else f"{stats.variance_factor:8.3f}"
        print(f"  {name:16s} n={stats.count:4d} variance factor {factor}")
    for scan, diagnostics in adjustment.scans.items():
        tag = "fixed" if diagnostics.fixed else (
            f"|d|={float(np.linalg.norm(diagnostics.displacement)):.3f} mm  "
            f"std<={diagnostics.translation_std_max_mm * 1e3:.1f} um, {diagnostics.rotation_std_max_rad * 1e6:.1f} urad"
        )
        print(f"  {scan:10s} {tag}")
    photo = adjustment.photogrammetry
    if photo is not None and photo.covariance.size:
        scale_error = "held" if photo.scale_std is None else f"±{photo.scale_std * 1e6:.0f} ppm"
        print(f"  photogrammetry: {len(photo.residuals)} points, scale {photo.similarity.scale:.6f} ({scale_error}), "
              f"rotation ±{photo.rotation_std_rad * 1e6:.0f} urad, translation ±{photo.translation_std_mm * 1e3:.0f} um")
    elif photo is not None:
        print(f"  photogrammetry: none of its {len(photo.unused)} matched points is on a sticker a scan observes")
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

    recorded = load_edge_exclusions(project)
    if not pairs:
        return recorded
    scans = load_scans(project)
    known = {scan.id for scan in scans.scans} if scans is not None else None
    recorded_pairs = {exclusion.pair for exclusion in recorded}
    one_run = [exclusion for exclusion in temporary_exclusions(parse_pair(label, known) for label in pairs) if exclusion.pair not in recorded_pairs]
    _warn_no_edge(project, scans, [exclusion.pair for exclusion in one_run])
    return [*recorded, *one_run]


def _warn_no_edge(project: Path, scans, pairs) -> None:
    """Say on stderr when a pair to leave out has no ICP edge in the cache (it then changes nothing)."""

    edges = load_edges(project, scans)
    computed_pairs = {frozenset(pair) for pair in (edges.records if edges else {})}
    for pair in pairs:
        if pair not in computed_pairs:
            print(f"warning: no ICP edge between {overlap_pair_label(pair)} is computed: leaving it out changes nothing now",
                  file=sys.stderr)


def build_edge_exclusions_parser() -> argparse.ArgumentParser:
    """Accept the project and how to list or change its overlap exclusions."""
    parser = argparse.ArgumentParser(
        prog="cloudet edge-exclusions",
        description="The ICP overlaps left out of the adjustment by a decision, with why and when "
                    "(registration/excluded_edges.json). Adjust, Check and `cloudet register` leave them out; "
                    "computing the ICP again does not bring them back. Changes apply at the next Adjust.",
    )
    parser.add_argument("project_dir", help="multi-scan project directory (scans.json)")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="the overlaps left out, and whether the adjustment in use left them out")
    add_action = actions.add_parser("add", help="record an overlap as left out")
    add_action.add_argument("pair", metavar="SCAN-SCAN", help="the two scans, e.g. scan_13-scan_12")
    add_action.add_argument("--reason", required=True, help="why it is left out (required)")
    add_action.add_argument("--date", default=None, help="the day it was decided (YYYY-MM-DD; default today)")
    remove_action = actions.add_parser("remove", help="use an overlap again (take it out of the record)")
    remove_action.add_argument("pair", metavar="SCAN-SCAN", help="the two scans, e.g. scan_13-scan_12")
    return parser


def run_edge_exclusions(args) -> int:
    """List or edit the project's decisions to leave overlaps out."""
    project = Path(args.project_dir)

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
                print(f"{overlap_pair_label(e.pair)}  {e.date or '?'}  {e.reason}{mark}")
            for e in (used or []):
                if e.pair not in {x.pair for x in cur}:
                    print(f"{overlap_pair_label(e.pair)}  left out by the adjustment in use ({e.reason}), not recorded")
            return 0
        a, b = parse_pair(args.pair, known)
        if args.action == "add":
            if args.date is not None:
                _date.fromisoformat(args.date)
            e = set_overlap_use(project, (a, b), use=False, note=args.reason, date=args.date, reason_required=True)
            _warn_no_edge(project, scans, [e.pair])
            print(f"recorded {overlap_pair_label(e.pair)} as left out ({e.date}: {e.reason}) in {exclusions_path(project)}; "
                  "it applies at the next Adjust")
        else:
            e = set_overlap_use(project, (a, b), use=True)
            print(f"{overlap_pair_label(e.pair)} is used again (was: {e.reason}); it applies at the next Adjust")
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _run_check(project: Path) -> int:
    """The exact leave-one-out check of the registration in use, saved and listed."""

    try:
        registration = load_registration(project)
        if registration is None:
            print(f"error: no registration in {project} (adjust first)", file=sys.stderr)
            return 1
        last_fraction = [-1.0]

        def progress(msg, frac):
            if frac - last_fraction[0] >= 0.1 or frac >= 1.0:
                last_fraction[0] = frac
                print(f"[{frac:4.0%}] {msg}", flush=True)

        checks = leave_one_out(project, load_settings(project).registration, progress=progress)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("  exact check (each observation left out, adjusted again):")
    _print_suspects(with_exact(registration, checks, include_quick=False), all_kinds=True)
    failures = sum("p" not in row for section in ("photogrammetry", "observations", "edges")
                   for row in checks[section].values())
    if failures:
        print(f"  {failures} observations could not be tested by refitting")
    print(f"wrote {leave_one_out_path(project, checks['adjustment_id'])}")
    return 0


def _print_suspects(doc: dict, *, all_kinds: bool) -> None:
    """The leave-one-out test of the registration ``doc``: a summary per kind and the suspect
    observations, most suspect first (photogrammetry points and ICP edges; with ``all_kinds`` also cones
    and stickers)."""

    counts = test_counts(doc)
    kinds = ("photogrammetry", "cones", "stickers", "edges") if all_kinds else ("photogrammetry", "edges")
    rows = []
    for point in (doc.get("photogrammetry") or {}).get("points", []):
        rows.append(("photogrammetry", f"{point['name']} (sticker {point['marker']})", point.get("test")))
    for overlap in doc.get("edges", []):
        if overlap.get("used"):
            rows.append(("edges", f"{overlap['source']}–{overlap['target']}", overlap.get("test")))
    if all_kinds:
        for observation in doc.get("observations", []):
            kind = "stickers" if observation.get("kind") == "sticker" else "cones"
            rows.append((kind, f"{observation['scan']} / {observation['marker']}", observation.get("test")))
    for kind in kinds:
        kind_counts = counts[kind]
        if not kind_counts["tested"]:
            continue
        suspect_count = kind_counts["strong"] + kind_counts["suspect"]
        method = "" if all_kinds else " (quick: every weight kept; --check for the exact test)"
        print(f"  leave-one-out, {kind}: {suspect_count} suspect ({kind_counts['strong']} strongly) "
              f"of {kind_counts['tested']} tested{method}")
        flagged = sorted(
            (row for row in rows if row[0] == kind and row[2] and row[2].get("level") in {"suspect", "strong"}),
            key=lambda row: -row[2]["chi2"],
        )
        for _kind, label, test in flagged:
            print(f"    {LEVEL_WORDS[test['level']]:17s} {label}: "
                  f"chi2 {test['chi2']:.1f} ({test['dof']} dof), p {test['p']:.2g}")


def _warn_stale_edges(project: Path, params) -> None:
    """Say on stderr when the saved ICP edges no longer match the clouds or the ICP settings, or
    pairs are left to compute (a cancelled run): when ``compute_edges`` would compute anything."""

    try:
        freshness = edge_freshness(project, params)
    except (OSError, ValueError) as e:
        print(f"warning: could not check whether the saved ICP edges are up to date ({e})", file=sys.stderr)
        return
    if not freshness.computed:
        print(f"warning: no ICP edges are saved; compute them with `cloudet register {project}`", file=sys.stderr)
        return
    if not freshness.stale:
        return
    if freshness.unverified_generation:
        print(f"warning: run `cloudet migrate {project}` to check whether the saved overlaps can be kept. "
              "Computing them again can invalidate checks and comparisons of earlier solutions.", file=sys.stderr)
        return
    why = []
    if freshness.params_changed:
        why.append("the ICP settings changed since")
    elif freshness.stale_scans:
        why.append(f"the clouds of {', '.join(freshness.stale_scans)} changed since")
    if freshness.missing_pairs:
        why.append(f"{len(freshness.missing_pairs)} pair(s) were never computed (a cancelled run?)")
    print(f"warning: the saved ICP edges are stale ({'; '.join(why)}); compute them again and adjust "
          f"with `cloudet register {project}`", file=sys.stderr)


def _write_register_report(project: Path, params, path: str, *, computed: bool = True) -> int:
    try:
        with capture_reads() as reads:
            rep = registration_report(project, params, sticker_inspection=unexported_stickers)
        out = Path(path)
        inputs = record_inputs(project, reads)
        body = json.loads(json.dumps(rep, default=float))
        report = identified_export(out, lambda target: target.write_text(format_report(rep), encoding="utf-8"),
                                   prefix=b"Registration report (transforms.json ")
        document = json_export(out.with_suffix(".json"), "registration_report", body, inputs=inputs)
        publish_exports((report, document), project=project, inputs=inputs)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not computed:
        print(f"nothing was computed: the report of the saved registration "
              f"(transforms.json of {rep.get('transforms_created', '?')})")
    print(f"wrote {out} and {out.with_suffix('.json')}")
    return 0
