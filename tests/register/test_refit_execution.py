"""Check refit ordering, selected observations and interrupted publications."""

from dataclasses import replace
import json
import os
import subprocess
import sys

import pytest

from cloudet.cli import main
from cloudet.data.checks import check_for_adjustment
from cloudet.data.registration_files import load_registration
from cloudet.data.settings import CloudetSettings, load_settings, save_settings
from cloudet.register import loo
from cloudet.register.check_refits import CheckRefits, RefitState
from cloudet.register.loo import CheckOptions, leave_one_out
from cloudet.register.results import adjust_project
from tests.support.reference_testbed import HELD, adjusted_with_a_moved_photo_point, saved_reference_project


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
def test_parallel_workers_inherit_priority(checked_reference):
    """Parallel check works at inherited low priority."""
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
