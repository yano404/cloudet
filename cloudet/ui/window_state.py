"""Attributes the window's mixins share, declared once with their defaults.

Every mixin inherits :class:`WindowState`, so each of these names exists from
the start, whatever the composition or construction order: code reads
``self.tree`` / ``self._ms_root`` directly instead of probing with
``hasattr`` / ``getattr``, and a misspelt name raises instead of silently
reading as "not there". Widgets are ``None`` until their ``_build_*`` method
runs. ``tests/test_window_state.py`` checks that an attribute one mixin reads
and another writes is declared here.

The open scan's point cloud and what is derived from it (display points, pick
index) are one :class:`LoadedCloud`, replaced only by :meth:`_set_cloud` and
extended only by :meth:`_attach_to_cloud`, which refuses results computed from
a cloud that is no longer open (a background index build finishing after a
scan switch).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from cloudet.ui.qt_helpers import route_vtk_messages_to_file


def _no_points() -> np.ndarray:
    a = np.zeros((0, 3))
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class LoadedCloud:
    """The open scan's cloud. ``display`` / ``grid`` were computed from ``points``."""

    points: np.ndarray
    path: str = ""
    display: np.ndarray | None = None
    grid: Any = None


_EMPTY_CLOUD = LoadedCloud(points=_no_points())


class WindowState:
    # -- project and edit state -------------------------------------------
    project_dir: Path | None = None
    settings: Any = None
    model: Any = None  # ProjectModel (EditStateMixin)
    _ms_root: Path | None = None
    _ms_scans: Any = None
    _ms_cloud_ram: Any = None
    _ms_marker_set: Any = None
    _ms_overlay_actors: tuple = ()
    _ms_overlay_ids: frozenset = frozenset()  # a set once a project is open
    _ms_transforms: MappingProxyType = MappingProxyType({})
    _rg_doc: Any = None
    _ws_current: str = ""
    _ws_tree_dbl_wired: bool = False
    _reduction: Any = None
    _rd_form_entity_id: str | None = None
    _view_frame: Any = None
    _vtk_log_path: Path | None = None
    _fit_log_path: Path | None = None
    cloud_edit_path: str = ""  # the cloud chosen to load (SOURCE card / open scan)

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
    def _base_display_xyz(self) -> np.ndarray | None:
        return self._cloud.display

    def _set_cloud(self, points=None, *, path: str = "", display=None, grid=None) -> None:
        """Replace the open cloud (``points=None``: no cloud)."""
        if points is None:
            self._cloud = _EMPTY_CLOUD
        else:
            self._cloud = LoadedCloud(points=points, path=str(path), display=display, grid=grid)

    def _attach_to_cloud(self, points, **derived) -> bool:
        """Store ``display=`` / ``grid=`` computed from ``points``.

        Returns False (and stores nothing) when ``points`` is not the open
        cloud any more.
        """
        if points is not self._cloud.points:
            return False
        self._cloud = replace(self._cloud, **derived)
        return True

    # -- per-mixin working state -------------------------------------------
    _cyl_seed_points: tuple = ()
    _entity_aux: Any = None
    _feat_candidates: tuple = ()
    _feat_overlay_items: tuple = ()
    _feat_side: int | None = None
    _grid_worker: Any = None
    _grid_worker_token: int = 0
    _group_actor_state: MappingProxyType = MappingProxyType({})
    _group_views: tuple = (None, ())
    _model_unsub: Any = None
    _pick_raw_hit: Any = None
    _settings_controls: tuple = ()
    _uv_plot: Any = None
    _uv_shown_key: Any = None
    _uv_view: Any = None
    _axes_widget: Any = None
    _n_displayed: int = 0

    # -- widgets (None until built) -----------------------------------------
    plotter = None
    tree = None
    browser_dock = None
    groups_dock = None
    uv_dock = None
    markers_dock = None
    registration_dock = None
    reduction_dock = None
    ws_add_btn = ws_badge = ws_combo = ws_stale_label = ws_toolbar = None
    cloud_label = project_label = project_card = source_card = source_meta_label = None
    groups_title = group_count_label = settings_dirty_label = settings_help_label = None
    fit_btn = fit_all_btn = merge_btn = delete_btn = save_all_btn = apply_btn = None
    fit_kind_cb = multiplane_cb = solo_cb = append_cb = None
    diam_box = diameter_fixed_cb = diameter_mm_spin = None
    feat_click_btn = feat_detect_btn = feat_height_spin = uv_diameter_mm_spin = None
    mk_table = ms_import_act = ms_open_btn = ms_register_btn = ms_row = None
    sc_names_cb = sc_reg_cb = sc_tree = None
    rg_inputs = None
    uv_bin_mm_spin = uv_clear_rect_btn = uv_clear_refit_btn = uv_fit_circle_btn = None
    uv_map_base_btn = uv_map_refit_btn = uv_meta_label = uv_range_spin = uv_refit_btn = None
    rd_tree = rd_stack = rd_apply_btn = rd_delete_btn = rd_reset_size_btn = None
    rd_axis_diam_spin = rd_axis_spin = rd_bind_combo = rd_export_frame_cb = None
    rd_frame_align_btn = rd_frame_axis = rd_frame_flip = rd_frame_origin = None
    rd_frame_status = rd_frame_survey_btn = rd_frame_yaw_kind = rd_frame_yaw_ref = rd_frame_yaw_to = None
    rd_id_edit = rd_id_form = rd_mode_update = rd_offset_slider = rd_op_combo = None
    rd_measure_a = rd_measure_a_lbl = rd_measure_add_btn = rd_measure_b = None
    rd_measure_del_btn = rd_measure_live = rd_measure_op = rd_measure_tree = None
    rd_patch_spin = rd_point_spin = rd_selection_label = rd_size_hint = None
