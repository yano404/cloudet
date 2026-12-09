"""Cli project."""

from __future__ import annotations

import sys
from pathlib import Path


def _project_command(project: Path, *, writes: bool, run) -> int:
    """Take editing rights before a command changes project records."""
    from cloudet.data.presence import project_cli_writer

    try:
        with project_cli_writer(project, enabled=writes):
            return run()
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
