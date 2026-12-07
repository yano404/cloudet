"""Real-window scenarios (tests/app_scenarios.py), each in its own process.

The whole window (every dock, the VTK views, the dialogs) is built and driven with Qt's ``offscreen``
platform: nothing is shown on any screen, so they run while you work and on machines without a display.
VTK draws off screen (cloudet.ui.qt_helpers.make_vtk_view). Set ``CLOUDET_GUI_E2E=0`` to skip them.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

from scenario_names import FAILS_ON_PURPOSE, SCRIPT, scenario_names  # noqa: E402


PLATFORM = None if os.environ.get("CLOUDET_GUI_E2E") == "0" else "offscreen"


SKIP = "CLOUDET_GUI_E2E=0"
pytestmark = pytest.mark.old_window


@pytest.mark.skipif(PLATFORM is None, reason=SKIP)
@pytest.mark.parametrize("scenario", sorted(set(scenario_names()) - FAILS_ON_PURPOSE))
def test_app_window_scenario(scenario):
    env = {**os.environ, "QT_QPA_PLATFORM": PLATFORM}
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


@pytest.mark.skipif(PLATFORM is None, reason=SKIP)
def test_a_scenario_fails_on_an_exception_outside_guard():
    """The scenarios' own process installs the same hooks as tests/conftest.py."""
    env = {**os.environ, "QT_QPA_PLATFORM": PLATFORM}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "unguarded_slot"], env=env, capture_output=True, text=True, timeout=300
    )
    assert proc.returncode != 0 and "excepthook: IndexError" in proc.stderr, proc.stdout + proc.stderr
