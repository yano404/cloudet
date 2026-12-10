"""State the whole window shares, declared once with its defaults.

The main window inherits :class:`WindowState`; each dock / feature is a
separate panel object that reads and writes this shared state only through
``panel.win``. Everything a single panel uses lives in that panel. Names
exist from the start, whatever the construction order, so code reads
``win.tree`` / ``win.project_root`` directly and a misspelt name raises instead of
silently reading as "not there". Widgets are ``None`` until built.
``tests/test_window_state.py`` checks that window attributes panels write are
declared here and that each has one writer module.

The open scan's point cloud and what is derived from it (display points, pick
index) are one :class:`LoadedCloud`, replaced only by :meth:`_set_cloud` and
extended only by :meth:`attach_to_cloud`, which refuses results computed from
a cloud that is no longer open (a background index build finishing after a
scan switch).
"""

from __future__ import annotations

from contextlib import contextmanager

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from cloudet.data.spatial_cache import display_key
from cloudet.gui.common.qt_helpers import route_vtk_messages_to_file


class WindowSignals(QObject):
    """What the window shares changed: panels connect to these instead of calling each other.

    * ``project_changed``: another project (``project_root``, ``scans``) or its scans changed;
    * ``registration_changed``: the adjustment in use (``registration_doc``) was read again;
    * ``open_scan_changed``: another scan is open (``open_scan``, ``phase``);
    * ``reduction_changed``: a new Reduce session (``reduction``);
    * ``edit_state_changed(change)``: the model's edit state changed (after the window has followed it).
    """

    project_changed = Signal()
    registration_changed = Signal()
    open_scan_changed = Signal()
    reduction_changed = Signal()
    edit_state_changed = Signal(object)

    # A listener's exception would stop at Qt (sys.excepthook) and the action that changed the state
    # would carry on as if it had succeeded. Panels connect with listen() and the state's owner emits
    # with notify(): every listener runs, then the first exception is raised again in the notifier,
    # where guard reports it like any error of the action (the review of stage 3).
    _caught: list | None = None

    def listen(self, signal, slot) -> None:
        """Connect ``slot`` to ``signal`` (one of the above) so that its errors reach :meth:`notify`."""
        def run(*args):
            try:
                slot(*args)
            except BaseException as e:  # noqa: BLE001 - handed to the notifier, raised there
                if self._caught is None:
                    raise
                self._caught.append(e)

        signal.connect(run)

    def notify(self, signal, *args) -> None:
        """Emit ``signal``; raise the first exception any listener raised (after all have run)."""
        outer, self._caught = self._caught, []
        try:
            signal.emit(*args)
        finally:
            caught, self._caught = self._caught, outer
        if caught:
            raise caught[0]


def _no_points() -> np.ndarray:
    a = np.zeros((0, 3))
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class LoadedCloud:
    """The open scan's cloud. ``display`` / ``grid`` were computed from ``points``;
    ``display`` with the display settings ``display_key`` (:func:`display_key`)."""

    points: np.ndarray
    path: str = ""
    display: np.ndarray | None = None
    display_key: tuple | None = None
    grid: Any = None


def frame_key(frame) -> tuple | None:
    """The view frame by value (renaming the entities it was made from changes nothing drawn)."""
    if frame is None:
        return None
    return (frame.origin.tobytes(), frame.rotation.tobytes())


_EMPTY_CLOUD = LoadedCloud(points=_no_points())


class WindowState:
    _signals: WindowSignals | None = None

    @property
    def signals(self) -> WindowSignals:
        """The window's change notifications (made on first use)."""
        if self._signals is None:
            self._signals = WindowSignals()
        return self._signals

    # -- project and edit state -------------------------------------------
    project_dir: Path | None = None
    settings: Any = None
    model: Any = None  # ProjectModel (EditStateMixin)
    project_root: Path | None = None
    old_single_project: bool = False  # the folder is an older single-scan project (not read; D57)
    scans: Any = None
    registration_doc: Any = None
    workspace: str = ""
    reduction: Any = None
    view_frame: Any = None
    _vtk_log_path: Path | None = None
    _fit_log_path: Path | None = None
    cloud_edit_path: str = ""  # the cloud chosen to load (SOURCE card / open scan)

    @property
    def open_scan(self) -> str | None:
        """The open scan (None before the project's model exists, or with no scan)."""
        if self.model is None:
            return None
        return self.model.open_sid

    @property
    def phase(self) -> str:
        return "register" if self.model is None else self.model.phase

    def set_work_dir(self, path: Path):
        self._set_work_dir(path)

    def set_cloud_source(self, path: str):
        self._set_cloud_source(path)

    def replace_cloud(self, points=None, **derived) -> None:
        """Publish the opened point cloud and any prepared display or index."""
        self._set_cloud(points, **derived)

    def batch_view_updates(self):
        """Defer rendering while replacing several parts of the displayed scan."""
        return self._view_batch()

    @property
    def display_point_count(self) -> int:
        """Number of points drawn for the opened cloud."""
        return self._n_displayed

    def _set_work_dir(self, path: Path) -> None:
        """Folder the open scan's groups, logs and recipe live in."""
        self.project_dir = Path(path)
        self._vtk_log_path = route_vtk_messages_to_file(self.project_dir / "vtk.log")
        self._fit_log_path = self.project_dir / "fit.log"

    def _set_cloud_source(self, path: str, *, note: str = "") -> None:
        """The cloud file to load (shown in the SOURCE card / PROJECT label)."""
        self.cloud_edit_path = str(path)
        if self.cloud_label is not None and path:
            self.cloud_label.setText(Path(path).name + note)
            self.cloud_label.setToolTip(str(path))

    # -- open cloud ----------------------------------------------------------
    _cloud: LoadedCloud = _EMPTY_CLOUD

    @property
    def full_points(self) -> np.ndarray:
        return self._cloud.points

    @property
    def cloud_path(self) -> str:
        return self._cloud.path

    @property
    def grid(self):
        """Pick index of the open cloud, or None until built."""
        return self._cloud.grid

    @property
    def base_display_xyz(self) -> np.ndarray | None:
        """Display points of the open cloud made with the current display settings (else None)."""
        c = self._cloud
        if c.display is None or self.settings is None or c.display_key != display_key(self.settings.view):
            return None
        return c.display

    def _cloud_misfit(self, n_points: int) -> str | None:
        """Why a cloud of ``n_points`` cannot be the open scan's (its manifest names another size,
        or its groups' point indices exceed it); None when it fits."""
        if n_points == 0 or self.model is None:
            return None
        groups = self.model.groups()
        if not groups:
            return None
        from cloudet.data.store import load_manifest

        src_n = ((load_manifest(self.project_dir) or {}).get("source") or {}).get("n_points") \
            if self.project_dir is not None else None
        if src_n is not None and int(src_n) != int(n_points):
            return f"source cloud mismatch: saved={int(src_n):,}, current={int(n_points):,}"
        for g in groups:
            if len(g.indices) and int(g.indices.max()) >= n_points:
                return f"{g.name}: indices exceed current cloud"
        return None

    def _open_groups_under_cloud(self, fn) -> str | None:
        """Run ``fn()`` (it changes the open scan's groups) with the loaded cloud set
        aside: the groups never see a cloud they do not fit. The cloud comes back (with its
        display points and index) only if they fit it; else it stays unloaded and the reason is
        returned."""
        with self._view_batch():  # the view is synced once, with the outcome
            kept = self._cloud
            self._cloud = _EMPTY_CLOUD
            self.view_inputs_changed()
            try:
                fn()
            finally:  # an exception too: the cloud comes back only to groups it fits
                misfit = self._cloud_misfit(len(kept.points)) if len(kept.points) else None
                if len(kept.points) and misfit is None:
                    self._cloud = kept
                    self.view_inputs_changed()
            return misfit

    def _set_cloud(self, points=None, *, path: str = "", display=None, display_key=None, grid=None) -> None:
        """Replace the open cloud (``points=None``: no cloud). ``display`` needs the
        ``display_key`` it was made with. A cloud the open scan's groups do not fit is
        refused (:class:`~cloudet.ui.errors.UserError`) and nothing changes."""
        if points is None:
            self._cloud = _EMPTY_CLOUD
        else:
            misfit = self._cloud_misfit(len(points))
            if misfit is not None:
                from cloudet.ui.errors import UserError

                raise UserError(misfit)
            if display is not None and display_key is None:
                raise ValueError("display points need the display settings they were made with")
            self._cloud = LoadedCloud(points=points, path=str(path), display=display, display_key=display_key,
                                      grid=grid)
        self.view_inputs_changed()

    def attach_to_cloud(self, points, **derived) -> bool:
        """Store ``display=`` / ``grid=`` computed from ``points``.

        Returns False (and stores nothing) when ``points`` is not the open
        cloud any more.
        """
        if points is not self._cloud.points:
            return False
        if derived.get("display") is not None and derived.get("display_key") is None:
            raise ValueError("display points need the display settings they were made with")
        self._cloud = replace(self._cloud, **derived)
        if "display" in derived:  # the index (grid) changes nothing drawn
            self.view_inputs_changed()
        return True

    # -- the 3D view's inputs changed ---------
    # The owners of what the view shows (cloud, view frame, display settings, solo, u-v, edit
    # state) say so here after writing; the window's listeners then make the view match.
    _view_prepare: Any = None  # makes derived data the listeners draw (display points); may pump
    _view_sync: Any = None  # the listeners (render_panel.sync_view, scans_panel.sync_overlays)
    _view_batch_depth: int = 0
    _view_marked: bool = False
    _view_running: bool = False
    _view_after: tuple = ()

    def view_inputs_changed(self) -> None:
        """Make the 3D view match its inputs now (or, inside :meth:`_view_batch` or while doing so,
        once afterwards). Nothing without listeners (windows under construction, test stand-ins)."""
        if self._view_sync is None:
            return
        if self._view_batch_depth or self._view_running:
            self._view_marked = True
            return
        self._view_running = True
        try:
            while True:
                self._view_marked = False
                if self._view_prepare is not None:
                    self._view_prepare()
                self._view_sync()
                if not self._view_marked:
                    break
        except BaseException:
            self._view_after = ()  # what waited for this sync is dropped with it
            raise
        finally:
            self._view_running = False
        self._run_after_view_sync()  # not running any more: what these change is synced again

    def _run_after_view_sync(self) -> None:
        after, self._view_after = self._view_after, ()
        for fn in after:
            fn()

    @contextmanager
    def _view_batch(self):
        """Changes inside are synced once, at the end (also when an exception leaves; then that
        exception is the one raised, not a failure of the sync). Inside a sync, the end leaves the
        sync and what waits for it to the sync running."""
        self._view_batch_depth += 1
        try:
            yield
        except BaseException:
            self._view_batch_depth -= 1
            if self._view_batch_depth == 0 and not self._view_running:
                try:
                    self._end_view_batch()
                except Exception:  # the exception that left the batch is the one to see
                    pass
            raise
        self._view_batch_depth -= 1
        if self._view_batch_depth == 0 and not self._view_running:
            self._end_view_batch()

    def _end_view_batch(self) -> None:
        if self._view_marked:
            self.view_inputs_changed()
        else:
            self._run_after_view_sync()

    def after_view_sync(self, fn) -> None:
        """Run ``fn`` once the view shows the current inputs (camera reset, counts of drawn points)."""
        if self._view_batch_depth or self._view_running:
            self._view_after = (*self._view_after, fn)
        else:
            fn()

    # -- working state used by more than one part --------------------------
    _entity_aux: Any = None
    _group_views: tuple = (None, ())
    _model_unsub: Any = None
    _unreadable_reported: Any = frozenset()
    _input_gate: Any = None
    pumping: int = 0
    closed: bool = False  # the window was closed: work queued by timers does nothing
    _render_now: Any = None  # the plotter's own render (see _install_render_hold)
    _render_hold: int = 0
    _render_pending: bool = False
    _uv_plot: Any = None
    _uv_view: Any = None
    _n_displayed: int = 0

    @property
    def face_map_plot(self):
        """The plot used to show circular marker overlays."""
        return self._uv_plot

    @property
    def face_map_data(self):
        """The current residual map used by marker controls."""
        return self._uv_view

    # -- widgets (None until built) -----------------------------------------
    plotter = None
    tree = None
    browser_dock = None
    groups_dock = None
    uv_dock = None
    markers_dock = None
    registration_dock = None
    review_dock = None
    reduction_dock = None
    measure_dock = None
    measure_uv_dock = None  # Measure's Residuals (stage 4)
    cloud_label = project_card = source_card = source_meta_label = None
    groups_title = group_count_label = settings_dirty_label = settings_help_label = None
    fit_btn = fit_all_btn = merge_btn = delete_btn = save_all_btn = apply_btn = None
    solo_cb = append_cb = None
    uv_diameter_mm_spin = None
    ms_row = None
    rd_tree = None
    rd_frame_align_btn = rd_frame_axis = rd_frame_flip = rd_frame_origin = None
    rd_frame_status = rd_frame_survey_btn = rd_frame_yaw_kind = rd_frame_yaw_ref = rd_frame_yaw_to = None
    rd_measure_tree = None
