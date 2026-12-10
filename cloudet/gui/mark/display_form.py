"""Structure the controls for point cloud display."""

from __future__ import annotations

from dataclasses import replace
from PySide6.QtWidgets import QComboBox

from cloudet.data.store import ViewSettings
from cloudet.gui.mark.settings_widgets import decimal_spin_box, integer_spin_box, setting_tip, settings_card, settings_label


class DisplayForm:
    """Build and read this part of the Mark settings form."""

    def __init__(self, settings):
        self.card = self._build_card(settings)

    @property
    def controls(self):
        """Controls whose changes should mark this form as edited."""
        return (self.voxel_size, self.maximum_points, self.maximum_overlay, self.downsample_backend,
                self.source_point_size, self.active_point_size, self.other_point_size)

    @property
    def point_sizes(self):
        """The three point sizes shared by Settings and the 3D gear."""
        return {"base_point_size": self.source_point_size, "active_point_size": self.active_point_size,
                "inactive_point_size": self.other_point_size}

    def _build_card(self, view):
        """DISPLAY: view-only settings (ViewSettings)."""
        self._make_display_controls(view)
        view_card, _view_box, view_form = settings_card(
            "DISPLAY",
            "View only. Does not change pick geometry or fit results.",
        )
        view_form.addRow(
            settings_label("Display voxel size", self.voxel_size.toolTip()),
            self.voxel_size,
        )
        view_form.addRow(
            settings_label("Maximum displayed points", self.maximum_points.toolTip()),
            self.maximum_points,
        )
        view_form.addRow(
            settings_label("Maximum points per overlay scan", self.maximum_overlay.toolTip()),
            self.maximum_overlay,
        )
        view_form.addRow(
            settings_label("Display downsampling method", self.downsample_backend.toolTip()),
            self.downsample_backend,
        )
        view_form.addRow(
            settings_label("Source cloud point size", self.source_point_size.toolTip()),
            self.source_point_size,
        )
        view_form.addRow(
            settings_label("Active group point size", self.active_point_size.toolTip()),
            self.active_point_size,
        )
        view_form.addRow(
            settings_label("Other groups point size", self.other_point_size.toolTip()),
            self.other_point_size,
        )
        return view_card

    def _make_display_controls(self, view) -> None:
        """DISPLAY: the view-only controls (ViewSettings)."""
        self.voxel_size = decimal_spin_box(
            view.display_voxel_size_mm,
            tip_text=setting_tip(
                "Display voxel size",
                "Sets display-only voxel spacing. Picking, fitting, and saving "
                "continue to use the full-resolution cloud. 0 disables the filter.",
                "3D display only",
                "display_voxel_size_mm",
                larger="draws fewer points and refreshes faster",
                smaller="draws a denser cloud and refreshes slower",
            ),
        )
        self.voxel_size.setSuffix(" mm")
        self.maximum_points = integer_spin_box(
            view.display_max_points,
            lo=100_000,
            tip_text=setting_tip(
                "Maximum displayed points",
                "Hard upper limit on the number of points uploaded for display.",
                "3D display only",
                "display_max_points",
                larger="shows a denser cloud but can slow interaction",
                smaller="improves interaction speed",
            ),
        )
        self.maximum_overlay = integer_spin_box(
            getattr(view, "overlay_max_points", 1_000_000),
            lo=10_000,
            tip_text=setting_tip(
                "Maximum points per overlay scan",
                "Upper limit on the points drawn for each other scan shown with the open one.",
                "3D display only",
                "overlay_max_points",
                larger="shows overlays denser but slows switching and interaction",
                smaller="switches and rotates faster",
            ),
        )
        self.downsample_backend = QComboBox()
        self.downsample_backend.addItems(["auto", "cupy", "open3d", "numpy"])
        self.downsample_backend.setCurrentText(
            getattr(view, "display_downsample_backend", "auto")
        )
        self.downsample_backend.setToolTip(
            setting_tip(
                "Display downsampling method",
                "Chooses how display points are thinned. auto uses CuPy when "
                "available, else NumPy; rendering remains in Qt / PyVista.",
                "3D display preparation only",
                "display_downsample_backend",
            )
        )
        self._make_point_size_controls(view)

    def _make_point_size_controls(self, view):
        self.source_point_size = decimal_spin_box(
            view.base_point_size,
            lo=0.5,
            hi=20,
            step=0.5,
            dec=1,
            tip_text=setting_tip(
                "Source cloud point size",
                "Controls the rendered point size of the original source cloud.",
                "3D display only",
                "base_point_size",
            ),
        )
        self.source_point_size.setSuffix(" px")
        self.active_point_size = decimal_spin_box(
            view.active_point_size,
            lo=0.5,
            hi=20,
            step=0.5,
            dec=1,
            tip_text=setting_tip(
                "Active group point size",
                "Controls the rendered point size of the currently selected group.",
                "3D display only",
                "active_point_size",
            ),
        )
        self.active_point_size.setSuffix(" px")
        self.other_point_size = decimal_spin_box(
            view.inactive_point_size,
            lo=0.5,
            hi=20,
            step=0.5,
            dec=1,
            tip_text=setting_tip(
                "Other groups point size",
                "Controls the rendered point size of groups that are not active.",
                "3D display only",
                "inactive_point_size",
            ),
        )
        self.other_point_size.setSuffix(" px")

    def read(self, current) -> ViewSettings:
        """Read the display controls, retaining fields outside the form."""
        # Fields not in the form (axis_*, cloud_cache_max_points, ...) keep their values.
        return replace(
            current,
            base_point_size=self.source_point_size.value(),
            active_point_size=self.active_point_size.value(),
            inactive_point_size=self.other_point_size.value(),
            display_voxel_size_mm=self.voxel_size.value(),
            display_max_points=self.maximum_points.value(),
            overlay_max_points=self.maximum_overlay.value(),
            display_downsample_backend=self.downsample_backend.currentText(),
        )

    def write(self, view):
        """Show the chosen display values."""
        self.voxel_size.setValue(view.display_voxel_size_mm)
        self.maximum_points.setValue(view.display_max_points)
        self.maximum_overlay.setValue(int(getattr(view, "overlay_max_points", 1_000_000)))
        self.downsample_backend.setCurrentText(
            getattr(view, "display_downsample_backend", "auto")
        )
        self.source_point_size.setValue(view.base_point_size)
        self.active_point_size.setValue(view.active_point_size)
        self.other_point_size.setValue(view.inactive_point_size)
