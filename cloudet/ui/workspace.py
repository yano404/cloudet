"""Workspaces: Mark → Register → Measure (Measure holds what Reduce was: the faces, the steps, the export).

UI-only. Data folders:

* Mark and Register both edit ``scans/<id>/`` (data phase ``register``).
* Measure picks a face once on every shown scan (``measure/<id>/`` groups, ``measure/faces.json`` names) and
  builds from the named faces (``reduction/recipe.json``).
"""

from __future__ import annotations

from dataclasses import dataclass

from cloudet.registration.multiscan import PHASE_MEASURE, PHASE_REGISTER

WS_MARK = "mark"
WS_REGISTER = "register"
WS_MEASURE = "measure"
WORKSPACES = (WS_MARK, WS_REGISTER, WS_MEASURE)


@dataclass(frozen=True)
class WorkspaceInfo:
    key: str
    title: str
    short: str
    color: str  # accent for toolbar / window title
    data_phase: str | None  # PHASE_* or None (Reduce keeps current)
    folder_hint: str
    docks: tuple[str, ...]  # attribute names of docks to show, tabbed in the right area (the first raised)
    toolbar: tuple[tuple[str, str], ...]  # (action_id, label)
    bottom_docks: tuple[str, ...] = ()  # docks of the bottom area (tabbed)


WORKSPACE_INFO: dict[str, WorkspaceInfo] = {
    WS_MARK: WorkspaceInfo(
        key=WS_MARK,
        title="Mark",
        short="Mark",
        color="#2c5aa0",
        data_phase=PHASE_REGISTER,
        folder_hint="scans/<id>/ · registration/markers.json",
        docks=("uv_dock", "markers_dock"),
        toolbar=(
            ("pick", "Pick"),
            ("fit", "Fit"),
            ("detect_on_face", "Detect on face"),
            ("export_markers", "Export markers"),
        ),
    ),
    WS_REGISTER: WorkspaceInfo(
        key=WS_REGISTER,
        title="Register",
        short="Register",
        color="#6b4ea2",
        data_phase=PHASE_REGISTER,
        folder_hint="registration/",
        docks=("registration_dock",),
        toolbar=(
            ("compute_edges", "Compute edges"),
            ("adjust", "Adjust"),
        ),
        bottom_docks=("review_dock",),
    ),
    WS_MEASURE: WorkspaceInfo(
        key=WS_MEASURE,
        title="Measure",
        short="Measure",
        color="#0d7a6f",
        data_phase=PHASE_MEASURE,
        folder_hint="measure/ · reduction/",
        # Residuals first (f1682aa's right dock), Review a tab beside it: the Browser and the right docks run the
        # window's full height (stage 5)
        docks=("measure_uv_dock", "review_dock", "reduction_dock", "measure_dock"),
        toolbar=(
            ("rd_offset", "Offset"),
            ("rd_intersect", "Intersect"),
            ("rd_export", "Export geometry"),
        ),
    ),
}

# Single-scan projects: only Mark + Measure (no multi-scan registration).

# QSettings key for per-workspace QMainWindow.saveState().
WS_LAYOUT_ORG = "cloudet"
WS_LAYOUT_APP = "cloudet"
def _layout_signature() -> str:
    """The workspaces' dock composition: a saved layout of another composition is not restored."""
    import hashlib

    text = ";".join(f"{k}:{','.join(i.docks)}|{','.join(i.bottom_docks)}" for k, i in sorted(WORKSPACE_INFO.items()))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


LAYOUT_SIGNATURE = _layout_signature()
LAYOUT_VERSION = int(LAYOUT_SIGNATURE[:6], 16)  # QMainWindow.saveState / restoreState's version
WS_LAYOUT_KEY = "workspace_layout/" + LAYOUT_SIGNATURE + "/{workspace}"
