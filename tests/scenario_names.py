"""Which functions of tests/app_scenarios.py are scenarios (kept apart: app_scenarios makes the
QApplication when imported, tests/test_app_window_e2e.py must not)."""

from __future__ import annotations

import ast
from pathlib import Path

SCRIPT = Path(__file__).with_name("app_scenarios.py")
FAILS_ON_PURPOSE = {"unguarded_slot"}  # tests/test_app_window_e2e.py checks that it fails


def scenario_names() -> list[str]:
    """Every public top-level function of app_scenarios.py taking only ``tmp`` (the project's folder):
    the suite runs them all, so a new scenario cannot be left out."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    return [f.name for f in tree.body
            if isinstance(f, ast.FunctionDef) and not f.name.startswith("_") and [a.arg for a in f.args.args] == ["tmp"]]
