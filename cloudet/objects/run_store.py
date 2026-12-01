"""Runs as the new window keeps them (layout design R8, R9): a trial is saved without changing what Measure uses, and
"use in Measure" is its own step.

* A run's solution is a kept adjustment: ``registration/transforms_<id>.json`` and its covariance files
  (:func:`cloudet.registration.results.save_registration` with the run's id as the name: the files the current
  window keeps an adjustment in). Its record is ``objects/runs/<id>.json`` (:mod:`cloudet.objects.runs`: its
  parent, the version of every input it read, and here its settings, the overlaps it left out and its
  adjustment's id). The solution is written first, the record last: a record means a whole solution.
* ``registration/transforms.json`` stays "the solution Measure uses" (the current window and Measure read it):
  :func:`use_in_measure` copies a run's solution there (:func:`cloudet.registration.results.use_kept`: the one
  before kept in ``previous/``, as Adjust keeps it). Which run Measure uses is the one whose adjustment id
  transforms.json carries.
* Names are given in the Runs tab (``objects/run_names.json``, every rename kept with the name before); a run
  without one is called by its id.
* :func:`compare_runs`: a trial against its parent — what it changed (settings, overlaps left out, inputs),
  each scan's pose change, the weights, and the observations the parent used and the trial left out against
  the trial's prediction of them.
"""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cloudet.objects.model import now
from cloudet.objects.runs import Run, check_run, load_runs, record_run, save_run
from cloudet.project.osfiles import glob_files
from cloudet.registration._jsonio import read_json, write_json_atomic

__all__ = ["check_run_name", "compare_runs", "measure_run", "next_run_id", "rename_run", "run_doc", "run_label", "run_names", "run_stale",
           "save_trial", "use_in_measure"]

_ID = re.compile(r"^r(\d{4,})$")


def _names_path(root) -> Path:
    return Path(root) / "objects" / "run_names.json"


def run_names(root: str | Path) -> dict:
    p = _names_path(root)
    if not p.is_file():
        return {}
    return dict(read_json(p).get("names") or {})


def check_run_name(root: str | Path, name: str, run_id: str | None = None) -> str:
    """The name, stripped, when a run (``run_id``; None: one about to be saved) may take it (ValueError: why
    not). Asked before anything is written."""
    name = str(name).strip()
    if not name:
        raise ValueError("a run's name cannot be empty")
    if name in (v for k, v in run_names(root).items() if k != run_id):
        raise ValueError(f"another run is called {name!r}")
    return name


def run_stale(root: str | Path, run: Run) -> tuple[bool, list[str]]:
    """Whether a run's inputs changed since it read them, and which. The inputs the run records itself (its
    settings, the overlaps it left out: in its solution and its record) do not count — the next Adjust's
    settings changed in the settings row say nothing about this run; :func:`check_run` for the files."""
    own = {k for k, key in (("settings", "settings"), ("edge_exclusions", "excluded_edges")) if key in run.extra}
    _stale, checks = check_run(root, run)
    changed = [c.input for c in checks if c.status != "same" and c.input not in own]
    return bool(changed), changed


def rename_run(root: str | Path, run_id: str, name: str, *, at: str | None = None) -> None:
    """Give a run a name (the name before kept in the file's edits)."""
    if run_id not in {r.id for r in load_runs(root)}:
        raise ValueError(f"no run {run_id!r}")
    name = check_run_name(root, name, run_id)
    p = _names_path(root)
    doc = read_json(p) if p.is_file() else {"version": 1, "names": {}, "edits": []}
    names = doc.setdefault("names", {})
    doc.setdefault("edits", []).append({"at": at or now(), "op": "rename run", "target": run_id,
                                        "before": names.get(run_id), "after": name})
    names[run_id] = name
    write_json_atomic(p, doc)


def run_label(run_id: str | None, names: dict) -> str:
    if run_id is None:
        return "—"
    return f"{names[run_id]} #{run_id}" if run_id in names else f"#{run_id}"


def next_run_id(root: str | Path) -> str:
    from cloudet.registration.files import registration_dir

    n = [int(m.group(1)) for r in load_runs(root) if (m := _ID.match(r.id))]
    reg = registration_dir(root)
    n += [int(m.group(1)) for f in (glob_files(reg, "transforms_r*.json") if reg.is_dir() else [])
          if (m := _ID.match(f.stem[len("transforms_"):]))]
    return f"r{max(n, default=0) + 1:04d}"


def save_trial(root: str | Path, res, versions: dict, *, parent: str | None, note: str = "") -> Run:
    """Save an adjustment (:class:`cloudet.registration.results.RegistrationResult`) as a run: its solution kept
    (transforms_<id>.json, not the one in use), then its record. ``versions``: the inputs' versions taken when
    the adjustment read them."""
    from cloudet.registration.edge_exclusions import exclusions_doc
    from cloudet.registration.files import load_registration, transforms_path
    from cloudet.registration.inputs import observation_kinds
    from cloudet.registration.results import save_registration

    if parent is not None and parent not in {r.id for r in load_runs(root)}:
        raise ValueError(f"no run {parent!r} to be the parent")
    rid = next_run_id(root)
    record_run(rid, versions)  # its inputs readable, before anything is written
    save_registration(root, res, name=rid)
    doc = load_registration(root, rid)
    run = record_run(rid, versions, parent=parent, note=note, adjustment_id=doc["adjustment_id"],
                     transforms=transforms_path(root, rid).name, settings=asdict(res.params),
                     kinds=observation_kinds(res.params), excluded_edges=exclusions_doc(res.edge_exclusions),
                     excluded_scans=list(res.excluded))
    save_run(root, run)
    return run


def run_doc(root: str | Path, run: Run) -> dict:
    """A run's solution (its kept transforms_<id>.json), checked to be the one its record names."""
    from cloudet.registration.files import load_registration

    doc = load_registration(root, run.id)
    if doc is None:
        raise ValueError(f"run {run.id}: its solution (transforms_{run.id}.json) is not there")
    if doc.get("adjustment_id") != run.extra.get("adjustment_id"):
        raise ValueError(f"run {run.id}: transforms_{run.id}.json is another adjustment than its record's")
    return doc


def measure_run(root: str | Path, runs=None) -> str | None:
    """The run Measure uses: the one whose adjustment id transforms.json carries (None: none, or the solution in
    use has no run record)."""
    from cloudet.registration.files import load_registration

    try:
        doc = load_registration(root)
    except (OSError, ValueError):
        return None
    if not doc:
        return None
    runs = load_runs(root) if runs is None else runs
    return next((r.id for r in runs if r.extra.get("adjustment_id") == doc.get("adjustment_id")), None)


def use_in_measure(root: str | Path, run_id: str) -> dict:
    """Make a run's solution the one Measure uses (transforms.json): the one before kept in previous/. Refused
    when its solution is not whole."""
    from cloudet.registration.results import use_kept

    run = next((r for r in load_runs(root) if r.id == run_id), None)
    if run is None:
        raise ValueError(f"no run {run_id!r}")
    run_doc(root, run)
    return use_kept(root, run_id)


# ---------------------------------------------------------------------- Compare (R8)


def _settings_diff(a: dict, b: dict) -> list[str]:
    out = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out.append(f"{k}: {a.get(k)!r} → {b.get(k)!r}")
    return out


def _pose_change(pa: dict, pb: dict) -> dict:
    """scan -> (µm at its centre, µrad) from the parent's pose to the trial's."""
    from cloudet.registration.se3 import so3_log

    out = {}
    for s, Ta in (pa.get("transforms") or {}).items():
        Tb = (pb.get("transforms") or {}).get(s)
        if Tb is None:
            out[s] = None
            continue
        Ta, Tb = np.asarray(Ta, float), np.asarray(Tb, float)
        c = np.asarray((pa.get("scans") or {}).get(s, {}).get("center") or [0.0, 0.0, 0.0], float)
        d = (Tb - Ta)[:3, :3] @ c + (Tb - Ta)[:3, 3]
        r = float(np.linalg.norm(so3_log(Tb[:3, :3] @ Ta[:3, :3].T)))
        out[s] = (float(np.linalg.norm(d)) * 1e3, r * 1e6)
    return out


def compare_runs(root: str | Path, params, parent: str, trial: str, *, cancelled=None) -> dict:
    """A trial against its parent (both runs' ids; ``""`` for the solution in use without a record). Returns
    {"changed": [...], "inputs": [...], "weights": {class: (parent, trial)}, "poses": {scan: (µm, µrad) | None},
    "left_out": [(kind, what, test | None, why)], "left_out_total": (chi2, dof, p) | None, "notes": [...]}.
    The left-out observations are predicted by the trial adjusted again from its inputs and settings (Check's
    way); when that no longer gives the saved trial (its inputs changed since) they are not predicted, said."""
    from scipy.stats import chi2 as chi2_dist

    from cloudet.registration.files import load_registration
    from cloudet.registration.inputs import inputs_in_use
    from cloudet.registration.loo import _same_as_saved
    from cloudet.registration.observations import EdgeObservation, PhotogrammetryObservations

    runs = {r.id: r for r in load_runs(root)}
    pa = load_registration(root, parent)
    pb = load_registration(root, trial)
    if pa is None or pb is None:
        raise ValueError("both solutions must be saved to be compared")
    out: dict = {"notes": []}
    changed = _settings_diff(pa.get("params") or {}, pb.get("params") or {})
    ea = {tuple(sorted(e["scans"])) for e in pa.get("excluded_edges") or []}
    eb = {tuple(sorted(e["scans"])) for e in pb.get("excluded_edges") or []}
    changed += [f"overlap {'–'.join(p)} left out" for p in sorted(eb - ea)]
    changed += [f"overlap {'–'.join(p)} used again" for p in sorted(ea - eb)]
    sa, sb = set(pa.get("excluded_scans") or []), set(pb.get("excluded_scans") or [])
    changed += [f"scan {s} left out" for s in sorted(sb - sa)] + [f"scan {s} used again" for s in sorted(sa - sb)]
    out["changed"] = changed or ["nothing in the settings or the overlaps left out"]
    ra, rb = runs.get(parent), runs.get(trial)
    out["inputs"] = []
    if ra is not None and rb is not None:
        out["inputs"] = [f"{k}: another version" for k in sorted(set(ra.inputs) | set(rb.inputs))
                         if ra.inputs.get(k, {}).get("sha256") != rb.inputs.get(k, {}).get("sha256")]
    wa = {k: c["weight_scale"] for k, c in (pa.get("classes") or {}).items()}
    wb = {k: c["weight_scale"] for k, c in (pb.get("classes") or {}).items()}
    out["weights"] = {k: (wa.get(k), wb.get(k)) for k in list(dict.fromkeys(list(wa) + list(wb)))}
    out["poses"] = _pose_change(pa, pb)

    # the observations the parent used and the trial did not: against the trial's prediction
    used_a = {(e["source"], e["target"]) for e in pa.get("edges", []) if e.get("used")}
    used_b = {(e["source"], e["target"]) for e in pb.get("edges", []) if e.get("used")}
    pts_a = {p["name"]: p for p in (pa.get("photogrammetry") or {}).get("points", [])}
    pts_b = {p["name"] for p in (pb.get("photogrammetry") or {}).get("points", [])}
    left_edges = sorted(used_a - used_b)
    left_pts = sorted(set(pts_a) - pts_b)
    out["left_out"], out["left_out_total"] = [], None
    if not left_edges and not left_pts:
        out["notes"].append("no overlap or photogrammetry point of the parent is left out of the trial")
        return out
    # whether the trial can still be reproduced is decided by adjusting it again (its own settings and overlaps
    # left out, from its record): a change of the next Adjust's settings does not stop it
    used_b_params, inp_b = inputs_in_use(root, params, trial)
    wb0 = {k: float(v) for k, v in wb.items()}
    b = inp_b.adjust(used_b_params, initial_weights=wb0)
    try:
        _same_as_saved(b, pb)
    except ValueError as e:
        out["notes"].append(f"the trial adjusted again is not the saved one ({e}): not predicted")
        out["left_out"] = [("ICP overlap", "–".join(p), None, "not predicted") for p in left_edges] + \
                          [("photogrammetry", n, None, "not predicted") for n in left_pts]
        return out
    if cancelled is not None and cancelled():
        return out
    _pa_params, inp_a = inputs_in_use(root, params, parent)
    scales = {k: c.weight_scale for k, c in b.classes.items()}
    total, dof = 0.0, 0
    edges_a = {(e.source, e.target): e for e in inp_a.edges}
    for pair in left_edges:
        e = edges_a.get(pair)
        scale = scales.get("edges", wa.get("edges", 1.0))
        t = EdgeObservation(e).prediction_test(b.solution, scale) if e is not None else None
        why = "" if "edges" in scales else "weight scale of the parent (the trial uses no overlap)"
        out["left_out"].append(("ICP overlap", "–".join(pair), t, why if t is not None else "not predicted"))
        if t is not None:
            total, dof = total + t.chi2, dof + t.dof
    b_photo = next((k for k in b.kinds if isinstance(k, PhotogrammetryObservations) and k.k), None)
    photo = inp_a.photogrammetry
    for name in left_pts:
        t, why = None, "not predicted: the trial has no photogrammetry (no similarity to predict with)"
        if b_photo is not None and photo is not None and name in photo.names:
            j = photo.names.index(name)
            t = b_photo.point_prediction_test(b.solution, photo.markers[j], photo.xyz[j],
                                              photo.covariance[3 * j: 3 * j + 3, 3 * j: 3 * j + 3],
                                              scales.get("photogrammetry", wa.get("photogrammetry", 1.0)))
            why = "" if t is not None else "not predicted: its sticker is not in the trial"
        out["left_out"].append(("photogrammetry", name, t, why))
        if t is not None:
            total, dof = total + t.chi2, dof + t.dof
    if dof:
        out["left_out_total"] = (total, dof, float(chi2_dist.sf(total, dof)))
    return out
