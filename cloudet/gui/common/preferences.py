"""Read and change display and work preferences for this Mac."""

from dataclasses import fields, replace

from PySide6.QtCore import QObject, Signal

from cloudet.data.settings import ViewSettings

from . import docks


POINT_SIZE_FIELDS = ("base_point_size", "active_point_size", "inactive_point_size")
DISPLAY_FIELDS = ("display_voxel_size_mm", "display_max_points", "overlay_max_points", "display_downsample_backend")
COMPUTE_FIELD = "compute_backend"
CACHE_FIELD = "cloud_cache_max_points"
COMPUTE_CHOICES = {"Auto": "auto", "CPU": "numpy", "GPU": "cupy"}
DOWNSAMPLING_CHOICES = {"Auto": "auto", "CPU (NumPy)": "numpy", "GPU (CuPy)": "cupy", "Open3D": "open3d"}
_PREFERENCES = "preferences/"


class MacPreferences(QObject):
    """Publish local changes to open views without writing project data."""

    changed = Signal(object)

    def __init__(self, settings=None):
        super().__init__()
        self._settings = docks.layout_settings() if settings is None else settings
        self.view = ViewSettings(**{field.name: self._read(field.name, field.default) for field in fields(ViewSettings)})
        self.compute_backend = self._read(COMPUTE_FIELD, "auto")

    def _read(self, name, default):
        try:
            value = self._settings.value(_PREFERENCES + name, default, type=type(default))
        except (TypeError, ValueError):
            return default
        if name == COMPUTE_FIELD:
            return value if value in COMPUTE_CHOICES.values() else default
        if name == "display_downsample_backend":
            return value if value in DOWNSAMPLING_CHOICES.values() else default
        return value

    def update(self, **values):
        """Save only changed fields, then let current views read the new values."""
        changed = {name: value for name, value in values.items()
                   if value != (self.compute_backend if name == COMPUTE_FIELD else getattr(self.view, name))}
        if not changed:
            return
        if COMPUTE_FIELD in changed:
            self.compute_backend = changed[COMPUTE_FIELD]
        self.view = replace(self.view, **{name: value for name, value in changed.items() if name != COMPUTE_FIELD})
        for name, value in changed.items():
            self._settings.setValue(_PREFERENCES + name, value)
        self.changed.emit(frozenset(changed))

    def restore(self, names):
        """Restore the defaults for the selected preferences page."""
        defaults = ViewSettings()
        self.update(**{name: "auto" if name == COMPUTE_FIELD else getattr(defaults, name) for name in names})
