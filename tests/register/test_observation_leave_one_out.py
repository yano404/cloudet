from __future__ import annotations

from dataclasses import replace
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from cloudet.cli import main
from cloudet.data.checks import check_for_adjustment
from cloudet.data.settings import load_settings, save_settings
from cloudet.register import loo
from cloudet.register.adjust import adjust
from cloudet.register.check_refits import CheckRefits, RefitState
from cloudet.register.loo import CheckOptions
from cloudet.data.markers import MarkerSet
from cloudet.core.se3 import skew
from tests.support.photo_network_testbed import photo_observations
from cloudet.data.markers import save_markers
from cloudet.data.photogrammetry import save_photogrammetry
from cloudet.register.photo_matching import match_project
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from tests.support.reference_testbed import HELD, observation_case, saved_reference_project


def _photo_prediction(a, k_name, p_xyz, C_k):
    """The gap of photogrammetry point (p_xyz, its sticker's estimate) in adjustment ``a`` (made
    without it) and its predicted covariance: C_k plus that of the prediction."""
    ph = a.photogrammetry
    S = ph.similarity
    m = k_name
    Y = S.scale * S.rotation @ (p_xyz - ph.centroid)
    gap = S.apply(p_xyz) - a.markers[m]
    n = a.covariance.shape[0]
    w = ph.covariance.shape[0]
    J = np.zeros((3, n))
    J[:, n - w : n - w + 3] = -skew(Y)
    J[:, n - w + 3 : n - w + 6] = np.eye(3)
    if w == 7:
        J[:, n - 1] = Y
    k = a.marker_columns[m]
    J[:, k : k + 3] = -np.eye(3)
    return gap, C_k + J @ a.covariance @ J.T


def test_photo_test_matches_omitted_gap():
    """The photogrammetry test is the gap to the adjustment without the point."""
    scans, markers, names, xyz, edges = observation_case()
    xyz = xyz.copy()
    bad = 4
    xyz[bad] += np.array([1.2, -0.8, 0.5])  # a wrong point (or a wrong pair)
    photo = photo_observations(names, xyz, fixed_scale=False)
    a = adjust(scans, markers, edges, photogrammetry=photo)
    for i in (bad, 11):
        keep = [j for j in range(len(names)) if j != i]
        rows = [3 * j + c for j in keep for c in range(3)]
        without = replace(photo, names=tuple(photo.names[j] for j in keep),
                          markers=tuple(photo.markers[j] for j in keep), xyz=photo.xyz[keep],
                          covariance=photo.covariance[np.ix_(rows, rows)])
        b = adjust(scans, markers, edges, photogrammetry=without)
        gap, C = _photo_prediction(b, names[i], photo.xyz[i], photo.covariance[3 * i : 3 * i + 3, 3 * i : 3 * i + 3])
        chi2 = float(gap @ np.linalg.solve(C, gap))
        t = a.photogrammetry.residuals[i].test
        assert t.dof == 3
        assert t.chi2 == pytest.approx(chi2, rel=2e-3), i
    assert a.photogrammetry.residuals[bad].test.level == "strong"
    assert sum(r.test.level != "ok" for r in a.photogrammetry.residuals) <= 2  # the other 29: ~1 % chance each


def test_cone_test_matches_omitted_gap():
    """A cone observations test is its gap to the adjustment without it."""
    scans, markers, names, xyz, edges = observation_case()
    obs = list(markers.observations)
    i = next(k for k, o in enumerate(obs) if o.scan == "b" and o.kind == "cone")
    obs[i] = replace(obs[i], xyz=tuple(np.asarray(obs[i].xyz) + np.array([2.5, 0.0, -1.5])))
    markers = MarkerSet(obs)
    a = adjust(scans, markers, edges)
    o = obs[i]
    b = adjust(scans, MarkerSet(obs[:i] + obs[i + 1 :]), edges)
    T = b.transforms["b"]
    y = T[:3, :3] @ np.asarray(o.xyz) + T[:3, 3]
    gap = y - b.markers[o.marker]
    n = b.covariance.shape[0]
    J = np.zeros((3, n))
    k = b.scan_columns["b"]
    J[:, k : k + 6] = np.hstack([-skew(y - b.origin), np.eye(3)])
    k = b.marker_columns[o.marker]
    J[:, k : k + 3] = -np.eye(3)
    C = o.sigma_mm**2 * np.eye(3) + J @ b.covariance @ J.T
    chi2 = float(gap @ np.linalg.solve(C, gap))
    r = next(r for r in a.observations if r.scan == "b" and r.marker == o.marker)
    assert r.test.chi2 == pytest.approx(chi2, rel=2e-3)
    assert r.test.level == "strong"


def test_skips_unsupported_observations():
    """A sticker seen by one scan, without photogrammetry: its observation decides its position alone.

    An observation nothing else checks is not tested.
    """
    scans, markers, names, xyz, edges = observation_case()
    a = adjust(scans, markers, edges)
    once = [r for r in a.observations if r.kind == "sticker"]
    assert once and all(r.test is None for r in once)
    cones = [r for r in a.observations if r.kind == "cone"]
    assert all(r.test is not None and r.test.dof == 3 for r in cones)


@pytest.fixture
def adjusted_with_a_moved_photo_point(tmp_path, capsys):
    from cloudet.data.photogrammetry import load_photogrammetry

    root = saved_reference_project(tmp_path)
    points = load_photogrammetry(root)
    bad = points.points[3]
    points = replace(points, points=[replace(point, xyz=tuple(np.asarray(point.xyz) + [1.5, 0, -1.0]))
                                     if point is bad else point for point in points.points])
    save_photogrammetry(root, points)
    settings = load_settings(root)
    settings.registration = HELD
    save_settings(root, settings)
    match_project(root, replace(HELD, photogrammetry_match_mm=5.0))
    capsys.readouterr()
    assert main(["register", str(root), "--adjust-only", "--no-edges", "--reference", "photogrammetry"]) == 0
    return root, bad.name, capsys.readouterr().out


def test_adjust_reports_suspect_photo(adjusted_with_a_moved_photo_point):
    """Adjust command reports the suspect photo point."""
    _, name, message = adjusted_with_a_moved_photo_point
    assert "reference: the photogrammetry frame" in message
    assert "leave-one-out, photogrammetry: 1 suspect (1 strongly) of 30 tested (quick" in message
    assert f"strongly suspect  {name} (sticker" in message


def test_saved_fit_flags_suspect_photo(adjusted_with_a_moved_photo_point):
    """Adjustment records the suspect photo point."""
    root, name, _ = adjusted_with_a_moved_photo_point
    document = load_registration(root)
    result = next(point["test"] for point in document["photogrammetry"]["points"] if point["name"] == name)
    assert result["level"] == "strong" and result["dof"] == 3 and result["p"] < 1e-3


def test_exact_check_flags_suspect_photo(capsys, adjusted_with_a_moved_photo_point):
    """Exact check reports the suspect photo point."""
    from cloudet.data.checks import leave_one_out_path

    root, name, _ = adjusted_with_a_moved_photo_point
    document = load_registration(root)
    assert main(["register", str(root), "--check"]) == 0
    message = capsys.readouterr().out
    assert "exact check" in message
    assert "leave-one-out, photogrammetry: 1 suspect (1 strongly) of 30 tested\n" in message
    assert "leave-one-out, cones" in message and f"strongly suspect  {name} (sticker" in message
    path = leave_one_out_path(root, document["adjustment_id"])
    assert path.name in message and path.is_file()


def test_exact_check_preserves_adjustment(adjusted_with_a_moved_photo_point):
    """Exact check preserves the adjustment."""

    root, _, _ = adjusted_with_a_moved_photo_point
    transforms = root / "registration" / "transforms.json"
    before = transforms.stat().st_mtime_ns
    assert main(["register", str(root), "--check"]) == 0
    assert transforms.stat().st_mtime_ns == before


def test_exact_tests_refit_each_omission(tmp_path):
    """Without variance components the exact check is the update formula Adjust saved; with them it
    re-estimates the factors without the observation. Saved with the adjustment's id: another
    adjustment does not read it.

    The exact check adjusts again without each observation.
    """
    from cloudet.register.loo import leave_one_out, load_leave_one_out

    root = saved_reference_project(tmp_path)
    adjust_project(root, HELD)
    doc = load_registration(root)
    res = leave_one_out(root, HELD)
    assert load_leave_one_out(root, doc) == res
    quick = {p["name"]: p["test"] for p in doc["photogrammetry"]["points"]}
    assert set(res["photogrammetry"]) == set(quick)
    for name, t in res["photogrammetry"].items():
        assert t["exact"] and t["chi2"] == pytest.approx(quick[name]["chi2"], rel=3e-3, abs=1e-3), name
    quick_obs = {f"{o['scan']}/{o['marker']}": o["test"] for o in doc["observations"] if o["test"]}
    assert set(res["observations"]) == set(quick_obs)  # the cones; a sticker seen once is not tested
    for k, t in res["observations"].items():
        assert t["chi2"] == pytest.approx(quick_obs[k]["chi2"], rel=3e-3, abs=1e-3), k
    vc = replace(HELD, variance_components=True)
    adjust_project(root, vc)
    new = load_registration(root)
    assert load_leave_one_out(root, new) is None  # it was the other adjustment's
    # shown as old (v2.3 E): its judgements marked stale, the adjustment's own quick test beside
    from cloudet.register import tables

    old = load_leave_one_out(root, new, old=True)
    assert old["stale"] and old["adjustment_id"] == doc["adjustment_id"] != new["adjustment_id"]
    assert old["adjustment_created"] == doc["created"]
    shown = tables.with_exact(new, old)
    p0, q0 = shown["photogrammetry"]["points"][0], new["photogrammetry"]["points"][0]
    assert p0["test"]["stale"] and p0["test"]["now"] == q0["test"]
    assert p0["test"]["chi2"] == res["photogrammetry"][p0["name"]]["chi2"]
    words, tip, _ = tables.judgement(p0["test"])
    assert words.endswith(" (old)") and tip.startswith("OLD") and "quick" in tip
    assert tables.judgement(res["photogrammetry"][p0["name"]])[0] in tables.LEVEL_WORDS.values()
    seen = []
    res = leave_one_out(
        root,
        vc,
        options=CheckOptions(kinds=("photogrammetry",)),
        progress=lambda m, f: seen.append(f),
    )
    assert len(res["photogrammetry"]) == 30 and not res["observations"] and seen[-1] == 1.0
    assert leave_one_out(root, vc, cancelled=lambda: True) is None


def _total_chi2(a):
    return sum(c.chi2 for c in a.classes.values())


def test_quick_test_matches_chi_squared_drop():
    """Baarda's group test, correlated points too: the test of point i is how much the fit improves
    when point i alone is let go (its block's variance made huge): the same as freeing a bias for it.

    The quick test is the drop in chi2 when the point gets a bias of its own.
    """
    scans, markers, names, xyz, edges = observation_case()
    xyz = xyz.copy()
    xyz[4] += [0.9, -0.5, 0.3]
    k = len(names)
    C = np.kron(np.eye(k), 0.1 ** 2 * np.eye(3)) + 0.05 ** 2 * np.kron(np.ones((k, k)), np.eye(3))  # correlated
    photo = replace(photo_observations(names, xyz), covariance=C)
    a = adjust(scans, markers, edges, photogrammetry=photo)
    for i in (4, 9):
        Ci = C.copy()
        Ci[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += 1e8 * np.eye(3)
        b = adjust(scans, markers, edges, photogrammetry=replace(photo, covariance=Ci))
        assert a.photogrammetry.residuals[i].test.chi2 == pytest.approx(_total_chi2(a) - _total_chi2(b), rel=2e-3), i


def test_changed_inputs_block_check(tmp_path):
    """Check adjusts the adjustment in use again: markers or matches changed since (a pair excluded,
    a marker moved) would judge other data under its id. Nothing is saved; Adjust again.

    The check refuses inputs changed since the adjustment.
    """
    from cloudet.data.markers import load_markers
    from cloudet.register.loo import leave_one_out

    root = saved_reference_project(tmp_path)
    adjust_project(root, HELD)
    m = load_markers(root)
    i = next(k for k, o in enumerate(m.observations) if o.kind != "sticker" and o.scan == "b")
    obs = list(m.observations)
    obs[i] = replace(obs[i], xyz=tuple(np.asarray(obs[i].xyz) + [4.0, 0, 0]))
    save_markers(root, replace(m, observations=obs))
    with pytest.raises(ValueError, match="Adjust again"):
        leave_one_out(root, HELD)
    assert not list((root / "registration" / "checks").glob("*.json"))


def test_changed_registration_blocks_report(tmp_path):
    """The check saves nothing when the registration changes meanwhile."""
    from cloudet.register.loo import leave_one_out

    root = saved_reference_project(tmp_path)
    adjust_project(root, HELD)
    seen = []

    def progress(msg, frac):  # another Adjust lands while the check runs
        if not seen:
            seen.append(1)
            adjust_project(root, HELD)

    with pytest.raises(ValueError, match="changed during the check"):
        leave_one_out(root, HELD, options=CheckOptions(kinds=("photogrammetry",)), progress=progress)
    assert not list((root / "registration" / "checks").glob("*.json"))


def test_exact_vce_check_preserves_values(tmp_path):
    """The exact check's values with variance components (photogrammetry, stickers normal / in face,
    cones each weighed ≠ 1): the photogrammetry points, the stickers no other scan sees (predicted by
    their point, its weight scaled) and the cones. Pinned at the refactor of the observations
    (decisions D56): a weight scale left out or a point's covariance not turned changes them.

    The exact check with variance components keeps its values.
    """
    from cloudet.register.loo import leave_one_out

    root = saved_reference_project(tmp_path)
    vc = replace(HELD, variance_components=True)
    a = adjust_project(root, vc).adjustment
    scales = {k: c.weight_scale for k, c in a.classes.items()}
    assert all(abs(s - 1.0) > 0.05 for s in scales.values()), scales  # every class weighs ≠ 1 here
    res = leave_one_out(root, vc)
    got = {**{k: v["chi2"] for k, v in res["photogrammetry"].items()},
           **{k: v["chi2"] for k, v in res["observations"].items()}}
    pinned = {"P00": 1.6384, "P01": 3.5835, "P02": 1.8633, "P03": 1.2072, "P04": 3.2788, "a/Sa5": 3.542,
              "a/T0": 8.7991, "a/T1": 4.0727, "b/Sb3": 1.8507, "b/T0": 5.1159, "b/T1": 0.3475, "c/Sc7": 1.231,
              "c/T0": 2.3649, "c/T1": 4.9769}
    for k, v in pinned.items():
        assert got[k] == pytest.approx(v, abs=2e-4), k


def test_exact_check_rotates_photo_point(tmp_path):
    """The same with each photogrammetry point's σ different along its axes (as the delivered CSV): its
    covariance must be turned into the common frame where it is compared (pinned, D56).

    The exact check turns an anisotropic point into the common frame.
    """
    from cloudet.register.loo import leave_one_out

    root = saved_reference_project(tmp_path, photo_covariance=np.diag([0.05, 0.1, 0.25]) ** 2)
    vc = replace(HELD, variance_components=True)
    result = adjust_project(root, vc)
    res = leave_one_out(root, vc, name=result.saved_solution_id or "")
    rows = {**res["photogrammetry"], **res["observations"]}
    assert rows["P02"]["chi2"] == pytest.approx(1.842, abs=2e-4)
    assert rows["a/Sa2"]["chi2"] == pytest.approx(rows["P02"]["chi2"], abs=2e-4)
    assert rows["P00"] == {"refit_state": RefitState.NOT_CONVERGED.value, "exact": False}


def test_exhausted_vce_cannot_enter_measure(tmp_path):
    """Exhausting vce keeps the solution out of measure."""
    from cloudet.register.solution_commands import use_in_measure

    root = saved_reference_project(tmp_path, photo_covariance=np.diag([0.05, 0.1, 0.25]) ** 2)
    active_id = load_registration(root)["adjustment_id"]
    result = adjust_project(root, replace(HELD, variance_components=True))
    kept = load_registration(root, result.saved_solution_id)
    assert kept["pose_converged"] and kept["vce_status"] == "iteration limit"
    with pytest.raises(ValueError, match="did not converge"):
        use_in_measure(root, result.saved_solution_id)
    assert load_registration(root)["adjustment_id"] == active_id


def test_same_pairs_keep_adjustment_current(tmp_path):
    """Matching the same points keeps the adjustment current."""
    from cloudet.register.photo_matching import match_project
    from cloudet.register.solution_commands import keep_solution
    from cloudet.data.solution_catalogue import solution_stale

    root = saved_reference_project(tmp_path)
    adjust_project(root, HELD)
    match_project(root, HELD)
    result = adjust_project(root, HELD, save=False)
    solution, _ = keep_solution(root, result, result.snapshot.versions())

    match_project(root, HELD)

    assert solution_stale(root, solution) == (False, [])


def test_restoring_use_restores_inputs(tmp_path):
    """Restoring an observations use restores the adjustments inputs."""
    from cloudet.data.markers import load_markers
    from cloudet.register.solution_commands import keep_solution
    from cloudet.data.solution_catalogue import solution_stale
    from cloudet.register.use_switch import set_use

    root = saved_reference_project(tmp_path)
    result = adjust_project(root, HELD, save=False)
    solution, _ = keep_solution(root, result, result.snapshot.versions())
    cone = next(row for row in load_markers(root).observations if row.kind == "cone" and row.use)
    key = "cone", cone.scan, cone.marker

    set_use(root, key, False, "leave out during inspection")
    assert solution_stale(root, solution)[0]
    set_use(root, key, True)

    assert solution_stale(root, solution) == (False, [])


@pytest.fixture
def checked_reference(tmp_path):
    root = saved_reference_project(tmp_path)
    adjust_project(root, HELD)
    return root


def test_iteration_limit_has_no_exact_test(checked_reference, monkeypatch):
    prepare = CheckRefits.from_adjustment

    def limited(inputs, used, full):
        refits = prepare(inputs, used, full)
        return replace(refits, start=replace(refits.start, max_iterations=1))

    monkeypatch.setattr(CheckRefits, "from_adjustment", staticmethod(limited))
    check = loo.leave_one_out(checked_reference, HELD, options=CheckOptions(kinds=("photogrammetry",)))
    limited_rows = [row for row in check["photogrammetry"].values()
                    if row.get("refit_state") == RefitState.NOT_CONVERGED]
    assert limited_rows and all(not row["exact"] and "p" not in row for row in limited_rows)


def test_cli_uses_project_limits(checked_reference, capsys):
    settings = load_settings(checked_reference)
    rules = replace(settings.rules, suspect_p=0.9, strong_p=0.2)
    save_settings(checked_reference, replace(settings, rules=rules))
    assert main(["register", str(checked_reference), "--check"]) == 0
    adjustment = load_registration(checked_reference)
    document = check_for_adjustment(checked_reference, adjustment["adjustment_id"])
    assert document["thresholds"] == {"strong_p": 0.2, "suspect_p": 0.9}
    rows = [row for row in document["photogrammetry"].values() if "p" in row]
    suspect = sum(rules.test_level(row["p"]) != "ok" for row in rows)
    strong = sum(rules.test_level(row["p"]) == "strong" for row in rows)
    assert suspect and all(row["level"] == rules.test_level(row["p"]) for row in rows)
    assert f"photogrammetry: {suspect} suspect ({strong} strongly) of {len(rows)} tested" in capsys.readouterr().out


def test_parallel_refits_keep_input_order(checked_reference):
    """Parallel refits preserve results in input order."""
    from cloudet.register.loo import leave_one_out

    options = CheckOptions(kinds=("photogrammetry", "cones"), save=False)
    before = leave_one_out(checked_reference, HELD, options=options)
    after = leave_one_out(checked_reference, HELD, options=replace(options, workers=2))
    assert before["photogrammetry"] and before["observations"]
    assert json.dumps(after) == json.dumps(before)


@pytest.fixture
def screened_photo_checks(adjusted_with_a_moved_photo_point):
    from cloudet.register.loo import CheckMode, leave_one_out

    root, name, _ = adjusted_with_a_moved_photo_point
    options = CheckOptions(kinds=("photogrammetry",), save=False)
    exact = leave_one_out(root, HELD, options=options)
    screened = leave_one_out(root, HELD, options=replace(options, mode=CheckMode.SCREEN))
    return exact["photogrammetry"], screened["photogrammetry"], name


def test_screening_refits_suspect_point(screened_photo_checks):
    """Screening refits the suspect observation."""
    exact, screened, suspect = screened_photo_checks
    assert screened[suspect] == exact[suspect]
    assert screened[suspect]["exact"] is True


def test_screening_labels_approximate_tests(screened_photo_checks):
    """Screening labels other observations as approximate."""
    _, screened, suspect = screened_photo_checks
    approximations = [test for name, test in screened.items() if name != suspect and not test["exact"]]
    assert approximations and all(test["p"] >= 0.05 for test in approximations)


def test_screening_uses_project_threshold(adjusted_with_a_moved_photo_point, monkeypatch):
    """Screening uses the projects suspect threshold."""

    root, name, _ = adjusted_with_a_moved_photo_point
    options = CheckOptions(kinds=("photogrammetry",), save=False)
    settings = load_settings(root)
    save_settings(root, replace(settings, rules=replace(settings.rules, suspect_p=0.10)))
    exact = loo.leave_one_out(root, HELD, options=options)
    fixed = loo.fixed_weight_tests

    def with_probability(adjustment):
        tests = fixed(adjustment)
        key = "photogrammetry", name
        return {**tests, key: replace(tests[key], p=0.07)}

    monkeypatch.setattr(loo, "fixed_weight_tests", with_probability)
    screened = loo.leave_one_out(root, HELD, options=replace(options, mode=loo.CheckMode.SCREEN))
    row = screened["photogrammetry"][name]
    assert row == exact["photogrammetry"][name]
    assert row["p"] < 0.10


def test_screening_keeps_exact_probabilities(checked_reference, monkeypatch):
    """Screening preserves saved exact probabilities."""

    options = CheckOptions(kinds=("photogrammetry",))
    exact = loo.leave_one_out(checked_reference, HELD, options=options)

    def recalculate(*_args):
        pytest.fail("A saved exact check was recomputed")

    monkeypatch.setattr(loo.CheckRefits, "evaluate", recalculate)
    screened = loo.leave_one_out(checked_reference, HELD, options=replace(options, mode=loo.CheckMode.SCREEN))
    assert screened["photogrammetry"] == exact["photogrammetry"]
    assert all(row["exact"] for row in screened["photogrammetry"].values())


@pytest.mark.parametrize("stop_at", ["launch", "first result", "last result"])
def test_cancelled_refits_leave_no_record(checked_reference, stop_at):
    """Cancelling parallel refits leaves no record."""
    from cloudet.register.loo import leave_one_out

    started, counts = [], []

    def completed(done, total):
        counts.append((done, total))

    def cancelled():
        if stop_at == "launch":
            return bool(started)
        if not counts:
            return False
        done, total = counts[-1]
        return done >= (1 if stop_at == "first result" else total)

    result = leave_one_out(
        checked_reference,
        HELD,
        options=CheckOptions(kinds=("photogrammetry",), workers=2),
        completed=completed,
        cancelled=cancelled,
        progress=lambda message, _: started.append(message),
    )

    done, total = counts[-1]
    assert total > 1
    assert done == {"launch": 0, "first result": 1, "last result": total}[stop_at]
    assert result is None
    assert not list((checked_reference / "registration" / "checks").glob("*.json"))


@pytest.mark.skipif(not hasattr(os, "getpriority"), reason="Unix process priorities")
def test_parallel_check_inherits_priority(checked_reference):
    """Parallel check works at inherited low priority."""
    from cloudet.data.settings import CloudetSettings, save_settings

    save_settings(checked_reference, CloudetSettings(registration=HELD))
    command = """
import os
import sys
from cloudet.data.settings import load_settings
from cloudet.register.loo import CheckOptions, leave_one_out

project = sys.argv[1]
assert os.getpriority(os.PRIO_PROCESS, 0) >= 15
rows = leave_one_out(project, load_settings(project).registration,
                     options=CheckOptions(kinds=("photogrammetry",), workers=2, save=False))
assert len(rows["photogrammetry"]) > 1
"""
    inherited = os.getpriority(os.PRIO_PROCESS, 0)
    priority = ["nice", "-n", str(15 - inherited)] if inherited < 15 else []
    completed = subprocess.run([*priority, sys.executable, "-B", "-c", command, str(checked_reference)],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
