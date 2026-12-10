"""Shared helpers for CloudetAppWindow (status, guard, settings help)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QHelpEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QToolTip, QWidget

from cloudet.core.array_backend import (
    cupy_unavailable_reason,
    device_name,
    resolve_compute_backend,
)
from cloudet.mark.group_model import Change
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.constants import SETTINGS_HELP_DEFAULT
from cloudet.ui.window_state import WindowState


# Input that starts something. Releases pass, so a press made before a long
# step never leaves a widget (or the VTK interactor) stuck pressed.
_USER_INPUT = frozenset({
    QEvent.MouseButtonPress,
    QEvent.MouseButtonDblClick,
    QEvent.Wheel,
    QEvent.KeyPress,
    QEvent.Shortcut,
    QEvent.ShortcutOverride,
    QEvent.ContextMenu,
    QEvent.DragEnter,
    QEvent.DragMove,
    QEvent.Drop,
    QEvent.TouchBegin,
    QEvent.TouchUpdate,
    QEvent.Close,
})
BUSY_MESSAGE = "busy: wait for the current step to finish (input ignored)"


class InputGate(QObject):
    """Drops user input to the app's own windows while a long step repaints.

    "Own" is the main window and every top-level window parented to it:
    floating docks and non-modal dialogs. A modal dialog that is open (shown by
    the step itself) still gets input; unrelated top-level windows do too.
    """

    def __init__(self, win, on_drop=None):
        super().__init__()
        self.win = win
        self.on_drop = on_drop
        self.dropped = 0

    def owns(self, obj) -> bool:
        if not isinstance(obj, QWidget):
            return False  # QWindow-level events reach the widget next
        modal = QApplication.activeModalWidget()
        w = obj.window()
        while w is not None:  # up through popups and dialogs to a top-level
            if w is modal:
                return False  # a modal dialog (and its popups) opened by the step itself
            if w is self.win:
                return True
            w = w.parentWidget()
        return False

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        if event.type() in _USER_INPUT and self.owns(obj):
            self.dropped += 1
            if self.on_drop is not None:
                self.on_drop()
            return True
        return False


class AppCommonMixin(WindowState):
    """Status bar, error guard, settings help event filter."""

    use_wait_cursor = True

    def build_shortcuts(self):
        self._build_shortcuts()

    def refresh_status_default(self):
        self._rebuild_status_default()

    def install_render_hold(self):
        self._install_render_hold()

    def rendering_held(self):
        return self._rendering_held()

    def refresh_source_metadata(self):
        self._update_source_meta()

    def append_fit_log(self, message: str) -> None:
        """Write an operation summary to the fit log of the open scan."""
        self._append_fit_log(message)

    def fit_timing_status(self, timing: dict) -> str:
        """Format the fit timing for the status bar."""
        return self._fit_timing_status(timing)

    def _build_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+S"), self, lambda: self.guard(self.groups_panel.save_all_groups))
        QShortcut(QKeySequence("F"), self, self._unless_register(lambda: self.guard(self.groups_panel.fit_active_group)))
        QShortcut(QKeySequence("Backspace"), self,
                  self._unless_register(lambda: self.guard(self.groups_panel.delete_active_selection)))
        rd_del = QShortcut(QKeySequence("Delete"), self.rd_tree)
        rd_del.setContext(Qt.WidgetWithChildrenShortcut)
        rd_del.activated.connect(
            lambda: self.guard(self.reduction_panel.reduction_delete_selected, busy=False)
        )
        if self.rd_measure_tree is not None:
            meas_del = QShortcut(QKeySequence("Delete"), self.rd_measure_tree)
            meas_del.setContext(Qt.WidgetWithChildrenShortcut)
            meas_del.activated.connect(
                lambda: self.guard(self.measure_panel.delete_selected, busy=False)
            )
        QShortcut(QKeySequence("M"), self, self._unless_register(self.append_cb.toggle))
        QShortcut(QKeySequence("V"), self, self._unless_register(self.solo_cb.toggle))

        # Depth cycling rides VTK's key path rather than Qt's: the render
        # widget keeps focus while picking, and there P (bound by
        # enable_point_picking) reaches us but Qt shortcuts do not.
        for keysym, delta in (("greater", +1), (">", +1),
                              ("less", -1), ("<", -1)):
            self.plotter.add_key_event(
                keysym,
                lambda d=delta: self.guard(lambda: self.review_panel.cycle(d), busy=False) if self.review_panel.active()
                else self.guard(lambda: self.groups_panel.cycle_pick_depth(d)),
            )
    def _unless_register(self, fn):
        """A group-editing key: nothing in Register (Register does not create or change groups)."""
        def run():
            if self.workspace == "register":
                return
            fn()
        return run

    def _register_settings_help(self, widget: QWidget, html: str):
        """Show setting help inside the window instead of a native tooltip."""
        self._settings_help_targets[widget] = html
        widget.installEventFilter(self)

    def eventFilter(self, watched, event):
        tree = self.tree
        if tree is not None and watched is tree.viewport():
            if event.type() == QEvent.ToolTip and isinstance(event, QHelpEvent):
                item = tree.itemAt(event.pos())
                if item is not None:
                    data = item.data(0, Qt.UserRole)
                    if data and data[0] == "plane":
                        tip = item.text(1).strip()
                        if tip:
                            QToolTip.showText(event.globalPos(), tip, tree)
                            return True
                QToolTip.hideText()
                return True
            if event.type() == QEvent.Leave:
                QToolTip.hideText()
        help_text = self._settings_help_targets.get(watched)
        if help_text is not None and self.settings_help_label is not None:
            if event.type() in (QEvent.Enter, QEvent.FocusIn):
                self.settings_help_label.setText(help_text)
            elif event.type() in (QEvent.Leave, QEvent.FocusOut):
                self.settings_help_label.setText(SETTINGS_HELP_DEFAULT)
        return super().eventFilter(watched, event)

    def _compute_status_suffix(self) -> str:
        try:
            resolved = resolve_compute_backend(self.settings.detection.compute_backend)
        except ImportError as e:
            return f"compute: error ({e})"
        if resolved == "cupy":
            name = device_name() or "CUDA"
            return f"compute: cupy ({name})"
        reason = cupy_unavailable_reason()
        if reason and self.settings.detection.compute_backend in ("auto", "cupy"):
            short = reason.splitlines()[0]
            if len(short) > 80:
                short = short[:77] + "..."
            return f"compute: numpy ({short})"
        return "compute: numpy"

    def _frame_status_text(self) -> str:
        fr = self.view_frame
        if fr is None:
            return "frame: survey"
        axis = fr.axis_id or "?"
        origin = fr.origin_id or "?"
        extra = ", flip" if fr.flip_z else ""
        if fr.yaw_id and fr.yaw_to:
            tag = "n:" if fr.yaw_kind == "plane" else ""
            extra += f", {tag}{fr.yaw_id}→{fr.yaw_to.upper()}"
        return f"frame: aligned ({axis}, {origin}{extra})"

    def _rebuild_status_default(self) -> None:
        ready = "Ready"
        ready += f"  |  {self._compute_status_suffix()}"
        ready += f"  |  {self._frame_status_text()}"
        if self._vtk_log_path is not None:
            ready += f"  |  VTK messages -> {self._vtk_log_path}"
        ready += f"  |  fit timing -> {self._fit_log_path}"
        self._status_default = ready

    def status(self, msg):
        self.statusBar().showMessage(str(msg))

    def _install_render_hold(self) -> None:
        """Route every render of the 3D view through :meth:`_render_or_hold`.

        Panels and PyVista (``add_points`` / ``add_mesh`` render by default)
        call ``plotter.render()``; with millions of points each call costs
        ~20 ms, and a scan switch made 40+ of them.
        """
        self._render_now = self.plotter.render
        self.plotter.render = self._render_or_hold

    def _render_or_hold(self, *args, **kwargs):
        if self._render_hold:
            self._render_pending = True
            return None
        return self._render_now(*args, **kwargs)

    @contextmanager
    def _rendering_held(self):
        """Renders requested inside become one render at the end (nesting allowed)."""
        self._render_hold += 1
        try:
            yield
        finally:
            self._render_hold -= 1
            if self._render_hold == 0 and self._render_pending:
                self._render_pending = False
                if self._render_now is not None:
                    self._render_now()

    def status_now(self, msg) -> None:
        """Show ``msg`` immediately without running the event loop (safe inside model commands)."""
        self.status(msg)
        self.statusBar().repaint()

    def compute_with_pump(self, fn, *, progress=None):
        """Run ``fn()`` off the UI thread and keep the window painted (pumping; input is dropped
        meanwhile, as in any pump) until it ends; return its result or raise its exception. Only
        where :meth:`pump` may be called (never inside a model command). ``fn`` must not touch Qt
        or the model: it computes from what it was given. ``progress()``: the step's text now (``fn``
        sets it from its thread); shown in the status line whenever it changes."""
        from cloudet.ui.workers import ComputeWorker

        worker = ComputeWorker(fn, parent=self)
        worker.start()
        said = None
        while not worker.wait(15):
            if progress is not None and (text := progress()) and text != said:
                said = text
                self.status_now(text)
            self.pump()
        worker.deleteLater()
        if worker.error is not None:
            raise worker.error
        return worker.result

    def pump(self) -> None:
        """Let the window repaint during a long step; the only place that runs the event loop.

        User input to the app's windows (main window, floating docks,
        non-modal dialogs) is dropped meanwhile, not queued, so a click can
        never start another action in the middle of this one (see
        :class:`InputGate`). Pumps may nest; the gate stays until the
        outermost one ends. Never call this inside a model command; use
        :meth:`status_now` there.
        """
        app = QApplication.instance()
        if self._input_gate is None:
            self._input_gate = InputGate(self)
        gate = self._input_gate
        before = gate.dropped
        if self._render_pending and self._render_now is not None and not self._view_running:
            # a pump is for showing progress: draw what an enclosing hold kept (not while the view is
            # being made to match its inputs: it renders once, when it is done)
            self._render_pending = False
            self._render_now()
        self.pumping += 1
        if self.pumping == 1:
            app.installEventFilter(gate)
        try:
            app.processEvents()
        finally:
            self.pumping -= 1
            if self.pumping == 0:
                app.removeEventFilter(gate)
        if gate.dropped != before:
            self.status_now(BUSY_MESSAGE)

    def _append_fit_log(self, message: str) -> None:
        """Append one line to project ``fit.log`` (fit timings and breakdown)."""
        try:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self._fit_log_path, "a", encoding="utf-8") as f:
                f.write(f"{stamp}  {message}\n")
        except OSError:
            pass

    def _format_fit_log_line(self, timing: dict, *, kind: str = "fit") -> str:
        plane_bits = " | ".join(
            f"p{p['plane_index']}:{p['status']} n={p['n_points']:,} "
            f"mad={p['mad_sigma_mm'] * 1e3:.0f}um"
            + (" BIMODAL" if p.get("bimodal") else "")
            for p in timing.get("planes") or []
        )
        mode = "multi" if timing.get("multi") else "single"
        parts = [
            f"{kind}  {timing['group']}  n_pts={timing['n_pts']:,}  "
            f"compute={timing['compute']}  ransac={timing.get('ransac_backend', '?')}  "
            f"mode={mode}",
        ]
        if timing.get("depth_s") is not None:
            parts.append(f"depth={timing['depth_s']:.3f}s")
        if timing.get("pick_s") is not None:
            parts.append(f"pick={timing['pick_s']:.3f}s")
        detail = timing.get("pick_detail") or {}
        if detail:
            parts.append(
                "pick_detail="
                + ",".join(
                    f"{k}={detail[k]:.3f}s"
                    for k in (
                        "neighbor_s",
                        "grid_build_s",
                        "neighbor_query_s",
                        "local_fit_s",
                        "progressive_s",
                        "accumulate_s",
                        "accumulate_dist_s",
                        "accumulate_lsq_s",
                        "accumulate_connect_s",
                    )
                    if k in detail
                )
            )
            if "n_candidates" in detail:
                parts.append(f"n_candidates={detail['n_candidates']:,}")
            if "n_neighbors" in detail:
                parts.append(f"n_neighbors={detail['n_neighbors']:,}")
        parts.append(f"fit={timing['fit_s']:.3f}s")
        parts.append(f"uv={timing['uv_s']:.3f}s")
        if timing.get("post_s") is not None:
            parts.append(f"post={timing['post_s']:.3f}s")
        if timing.get("wall_s") is not None:
            parts.append(f"wall={timing['wall_s']:.3f}s")
        else:
            parts.append(f"total={timing['total_s']:.3f}s")
        parts.append(plane_bits)
        return "  ".join(parts)

    def _fit_timing_status(self, timing: dict) -> str:
        if timing.get("wall_s") is not None:
            bits = []
            if timing.get("depth_s") is not None and timing["depth_s"] > 0.005:
                bits.append(f"depth {timing['depth_s']:.2f}s")
            if timing.get("pick_s") is not None:
                bits.append(f"pick {timing['pick_s']:.2f}s")
            bits.append(f"fit {timing['fit_s']:.2f}s")
            bits.append(f"uv {timing['uv_s']:.2f}s")
            if timing.get("post_s") is not None:
                bits.append(f"ui {timing['post_s']:.2f}s")
            return " + ".join(bits) + f" = {timing['wall_s']:.2f}s"
        return (
            f"fit {timing['fit_s']:.2f}s + uv {timing['uv_s']:.2f}s "
            f"= {timing['total_s']:.2f}s"
        )

    def log_fit_timing(self, timing: dict, *, kind: str = "fit") -> None:
        self._append_fit_log(self._format_fit_log_line(timing, kind=kind))

    def set_settings_dirty(self, dirty: bool):
        self._settings_dirty = bool(dirty)
        if self.settings_dirty_label is None:
            return
        if dirty:
            self.settings_dirty_label.setText("Unsaved changes")
            self.settings_dirty_label.setObjectName("badgeWarn")
            self.apply_btn.setEnabled(True)
        else:
            self.settings_dirty_label.setText("Saved")
            self.settings_dirty_label.setObjectName("muted")
        self.settings_dirty_label.style().unpolish(self.settings_dirty_label)
        self.settings_dirty_label.style().polish(self.settings_dirty_label)

    def _update_source_meta(self):
        if self.source_meta_label is None:
            return
        if len(self.full_points) == 0:
            self.source_meta_label.setText("0 pts loaded")
        else:
            self.source_meta_label.setText(
                f"{len(self.full_points):,} pts loaded  |  {self._n_displayed:,} displayed"
            )
        self.groups_panel.update_project_labels()

    def sync_action_states(self):
        if self.fit_btn is None:
            return
        has_groups = bool(self.groups)
        has_cloud = len(self.full_points) > 0
        active = self.active_group() is not None
        selected = len(self.groups_panel.selected_group_ids()) if self.tree is not None else 0
        self.fit_btn.setEnabled(active and has_cloud)
        self.fit_all_btn.setEnabled(has_groups and has_cloud)
        self.merge_btn.setEnabled(selected >= 2 and has_cloud)
        self.delete_btn.setEnabled(active)
        self.save_all_btn.setEnabled(has_groups and has_cloud)
        self.group_count_label.setText(f"{len(self.groups)} groups")

    def background_operation_pending(self) -> bool:
        """Whether a worker owns the input until its completion callback."""
        return False

    def guard(self, fn, *, busy: bool = True) -> bool:
        """Run a user action; returns False if it was refused.

        A busy action drops the input that arrived while it ran (see
        :meth:`pump`): a click on its button meanwhile does not run it again.

        An action started from inside the event loop another action is pumping
        (a timer or signal; user input cannot get there, see :meth:`pump`) is
        refused. Widgets that already show the refused edit (a renamed tree
        row) are then redrawn from the model, so the screen never shows
        something the model does not hold.
        """
        if self.pumping:
            self.status_now(BUSY_MESSAGE)
            QTimer.singleShot(0, self._resync_views)
            return False
        cursor = busy and self.use_wait_cursor
        try:
            if cursor:
                QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                with self._rendering_held():  # one render of the 3D view per action
                    fn()
            finally:
                if busy and not self.background_operation_pending():
                    # Input that arrived while the action ran (a second click
                    # on its button) is queued: drop it, as during the action's
                    # own pumps, so it never runs once the action is over.
                    try:
                        self.pump()
                    finally:
                        if cursor:
                            QApplication.restoreOverrideCursor()
        except UserError as e:
            self.status(str(e))
        except Exception as e:  # OSError: shown only (report_exception skips it)
            report_exception(e, "action")
            self.status(f"error: {e}")
        return True

    def _resync_views(self) -> None:
        """Redraw everything that shows edit state, once no step is pumping."""
        if self.pumping:
            QTimer.singleShot(100, self._resync_views)
            return
        self._render_edit_state(Change(frozenset({"groups", "view"}), frozenset()))
