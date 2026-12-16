"""Qt/VTK startup helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pyvista as pv

# vtkOutputWindow only borrows the Python wrappers, so they must outlive the call.
_VTK_LOG_KEEPALIVE: list = []


def route_vtk_messages_to_file(path: Path) -> Path | None:
    """Send VTK's own errors and warnings to *path* instead of the console.

    ``import pyvista`` unconditionally calls ``send_errors_to_logging()``, which
    hands every VTK message to the unconfigured root logger. Long OpenGL
    messages re-enter that handler and bury the terminal under repeated
    ``PyVista error in handling VTK error message``. Writing straight to a file
    removes the logging round-trip and keeps the original text readable.

    ``CLOUDET_VTK_LOG=0`` keeps PyVista's default; any other value is used as the
    log path.
    """
    setting = os.environ.get("CLOUDET_VTK_LOG", "")
    if setting == "0":
        return None
    if setting not in ("", "1"):
        path = Path(setting).expanduser()
    try:
        if setting not in ("", "1"):
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.parent.is_dir():
            return None
        _VTK_LOG_KEEPALIVE.extend(pv.set_error_output_file(path))
    except Exception:
        return None
    return path
