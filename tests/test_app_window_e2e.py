"""Real-window scenarios (tests/app_scenarios.py), each in its own process.

The full window needs a Qt platform that can host the VTK widget, so these run
only where one is available: macOS (``cocoa``) or Linux with a display
(``xcb``). Set ``CLOUDET_GUI_E2E=0`` to skip them. They run with ``CLOUDET_BACKGROUND=1``
(cloudet/ui/background.py): the windows open without taking the user's focus.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

SCRIPT = Path(__file__).with_name("app_scenarios.py")


def _platform() -> str | None:
    if os.environ.get("CLOUDET_GUI_E2E") == "0":
        return None
    if sys.platform == "darwin":
        return "cocoa"
    if sys.platform.startswith("linux") and os.environ.get("DISPLAY"):
        return "xcb"
    return None


PLATFORM = _platform()
# passed on to the scenarios: the autouse fixture clears CLOUDET_* from this process before each test
_PASS_ON = {k: os.environ[k] for k in ("CLOUDET_FOCUS_TRACE", "CLOUDET_BACKGROUND_LOG") if k in os.environ}


@pytest.mark.skipif(PLATFORM is None, reason="no Qt platform that can host the VTK view")
@pytest.mark.parametrize(
    "scenario",
    [
        "single_scan", "multi_scan", "faces_and_features", "cylinder", "resources",
        "reduction_per_scan", "unreadable_group", "unreadable_markers", "settings_controls", "active_plane_box", "display_follows_settings", "cloud_that_does_not_fit", "groups_that_do_not_fit_the_open_cloud", "view_follows_inputs", "old_cloud_freed_during_switch", "fit_keeps_the_window_painted", "busy_input", "grid_builds", "group_display", "group_display_switch", "render_once",
        "close_during_edges", "render_hold", "group_display_scans", "group_display_error", "every_button",
        "layout_saved_on_close", "reduce_across_scans", "faces_named_across_scans", "layout_rules", "review_register",
        "one_scan_measure_reduce",
    ],
)
def test_app_window_scenario(scenario):
    env = {**os.environ, **_PASS_ON, "QT_QPA_PLATFORM": PLATFORM, "CLOUDET_BACKGROUND": "1"}
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", str(SCRIPT), scenario],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    out = "\n".join(
        line for line in (proc.stdout + proc.stderr).splitlines() if not line.startswith("qt.")
    )
    assert proc.returncode == 0 and proc.stdout.rstrip().endswith("ok"), out[-4000:]


@pytest.mark.skipif(PLATFORM is None, reason="no Qt platform that can host the VTK view")
def test_a_scenario_fails_on_an_exception_outside_guard():
    """The scenarios' own process installs the same hooks as tests/conftest.py."""
    env = {**os.environ, **_PASS_ON, "QT_QPA_PLATFORM": PLATFORM, "CLOUDET_BACKGROUND": "1"}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "unguarded_slot"], env=env, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode != 0 and "excepthook: IndexError" in proc.stderr, proc.stdout + proc.stderr
