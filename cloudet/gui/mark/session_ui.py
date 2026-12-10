"""Shared helpers for CloudetAppWindow (status, guard, settings help)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QHelpEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QToolTip, QWidget

from cloudet.core.array_backend import (
    cupy_unavailable_reason,
    device_name,
    resolve_compute_backend,
)
from cloudet.gui.common.errors import UserError, report_exception
from cloudet.gui.mark.state import WindowState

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
        QShortcut(QKeySequence("F"), self, lambda: self.guard(self.groups_panel.fit_active_group))
        QShortcut(QKeySequence("Backspace"), self,
                  lambda: self.guard(self.groups_panel.delete_active_selection))
        QShortcut(QKeySequence("M"), self, self.append_cb.toggle)
        QShortcut(QKeySequence("V"), self, self.solo_cb.toggle)

        # Depth cycling rides VTK's key path rather than Qt's: the render
        # widget keeps focus while picking, and there P (bound by
        # enable_point_picking) reaches us but Qt shortcuts do not.
        for keysym, delta in (("greater", +1), (">", +1),
                              ("less", -1), ("<", -1)):
            self.plotter.add_key_event(
                keysym,
                lambda change=delta: self.guard(lambda: self.groups_panel.cycle_pick_depth(change)),
            )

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
        """Report a failed Mark command and batch its visible drawing."""
        try:
            with self.rendering_held():
                fn()
        except UserError as error:
            self.status(str(error))
        except Exception as error:
            report_exception(error, "action")
            self.status(f"error: {error}")
        return True
