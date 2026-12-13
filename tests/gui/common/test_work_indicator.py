"""Show shared work while the user is free to switch workspaces."""

import pytest
from PySide6.QtWidgets import QStatusBar

from cloudet.gui.common.work_activity import WorkActivity
from cloudet.gui.common.work_indicator import WorkIndicator


@pytest.fixture
def indicator(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    activity = WorkActivity(bar)
    display = WorkIndicator(bar, activity)
    bar.show()
    yield activity, display


def test_shows_work_until_it_completes(indicator):
    activity, display = indicator
    assert display.isHidden()

    job = activity.begin("ICP only")
    assert display.toolTip() == "Computing ICP only…"
    assert display.mark.timer.isActive()

    activity.finish(job)

    assert display.toolTip().startswith("ICP only done · ")
    assert display.mark.state == "done"


def test_failure_stays_until_next_job(indicator):
    """Shows the failure until the next job."""
    activity, display = indicator
    job = activity.begin("Detect")

    activity.finish(job, failure="Detect: 1 not stored")

    assert display.toolTip() == "Detect: 1 not stored"
    assert display.mark.state == "failed"
    activity.begin("Adjust")
    assert "Adjust" in display.toolTip()


def test_shows_both_running_jobs(indicator):
    activity, display = indicator
    activity.begin("ICP only")
    activity.begin("Pre-check")

    assert display.toolTip() == "2 jobs: ICP only, Pre-check"


def test_cancel_leaves_no_result(indicator):
    """A cancelled job leaves no initial result."""
    activity, display = indicator
    job = activity.begin("Compare")

    activity.finish(job, cancelled=True)

    assert display.isHidden()


def test_shows_progress_for_counted_work(indicator):
    activity, display = indicator
    job = activity.begin("Check")
    activity.report(job, 120, 374)

    assert display.accessibleName() == "Computing Check… 120 / 374"


def test_displays_the_stage_before_counting(indicator):
    from cloudet.gui.common.work_activity import ProgressLabels

    activity, display = indicator
    activity.begin("Check", progress_labels=ProgressLabels("fixed weights", "exact"))
    assert display.accessibleName() == "Computing Check… fixed weights"


def test_displays_the_unit_of_counted_work(indicator):
    from cloudet.gui.common.work_activity import ProgressLabels

    activity, display = indicator
    job = activity.begin("Check", progress_labels=ProgressLabels("fixed weights", "exact"))
    activity.report(job, 1, 3)
    assert display.accessibleName() == "Computing Check… 1 / 3 exact"


def test_tooltip_estimates_remaining_time(indicator, monkeypatch):
    from cloudet.gui.common import work_activity

    clock = iter([0.0, 2.0, 8.0])
    monkeypatch.setattr(work_activity, "monotonic", lambda: next(clock))
    activity, display = indicator
    job = activity.begin("Check")
    activity.report(job, 0, 10)
    activity.report(job, 2, 10)

    assert "Check: about 24 s remaining" in display.toolTip()


@pytest.mark.parametrize(("count", "total"), [(1, 10), (11, 10), (2, 9)])
def test_progress_ignores_an_invalid_count(indicator, count, total):
    activity, display = indicator
    job = activity.begin("Check")
    activity.report(job, 2, 10)

    activity.report(job, count, total)

    assert display.accessibleName() == "Computing Check… 2 / 10"
