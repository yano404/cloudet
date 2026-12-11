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


def test_shows_the_failure_until_the_next_job(indicator):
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


def test_a_cancelled_job_leaves_no_initial_result(indicator):
    activity, display = indicator
    job = activity.begin("Compare")

    activity.finish(job, cancelled=True)

    assert display.isHidden()
