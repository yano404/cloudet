"""Read and change display and work preferences for this Mac."""

from dataclasses import fields, replace

from PySide6.QtCore import QObject, Signal

from cloudet.data.settings import ViewSettings

from . import docks
from .appearance import DEFAULT_DIFFERENCE_COLOURS, DIFFERENCE_COLOURS


POINT_SIZE_FIELDS = ("base_point_size", "active_point_size", "inactive_point_size")
DISPLAY_FIELDS = ("display_voxel_size_mm", "display_max_points", "overlay_max_points", "display_downsample_backend")
COMPUTE_FIELD = "compute_backend"
CACHE_FIELD = "cloud_cache_max_points"
DIFFERENCE_COLOURS_FIELD = "difference_colours"
COMPUTE_CHOICES = {"Auto": "auto", "CPU": "numpy", "GPU": "cupy"}
DOWNSAMPLING_CHOICES = {"Auto": "auto", "CPU (NumPy)": "numpy", "GPU (CuPy)": "cupy", "Open3D": "open3d"}
_LOCAL_DEFAULTS = {COMPUTE_FIELD: "auto", DIFFERENCE_COLOURS_FIELD: DEFAULT_DIFFERENCE_COLOURS}
_CHOICES = {
    COMPUTE_FIELD: COMPUTE_CHOICES.values(),
    "display_downsample_backend": DOWNSAMPLING_CHOICES.values(),
    DIFFERENCE_COLOURS_FIELD: DIFFERENCE_COLOURS,
}
_PREFERENCES = "preferences/"


class MacPreferences(QObject):
    """Publish local changes to open views without writing project data."""

    changed = Signal(object)
    difference_colours_changed = Signal(str)

    def __init__(self, settings=None):
        super().__init__()
        self._settings = docks.layout_settings() if settings is None else settings
        self.view = ViewSettings(**{field.name: self._read(field.name, field.default) for field in fields(ViewSettings)})
        self.compute_backend = self._read(COMPUTE_FIELD, _LOCAL_DEFAULTS[COMPUTE_FIELD])
        self.difference_colours = self._read(DIFFERENCE_COLOURS_FIELD, DEFAULT_DIFFERENCE_COLOURS)

    def _read(self, name, default):
        try:
            value = self._settings.value(_PREFERENCES + name, default, type=type(default))
        except (TypeError, ValueError):
            return default
        choices = _CHOICES.get(name)
        return value if choices is None or value in choices else default

    def update(self, **values):
        """Save only changed fields, then let current views read the new values."""
        changed = {name: value for name, value in values.items()
                   if value != getattr(self if name in _LOCAL_DEFAULTS else self.view, name)}
        if not changed:
            return
        self.view = replace(self.view, **{name: value for name, value in changed.items() if name not in _LOCAL_DEFAULTS})
        for name, value in changed.items():
            if name in _LOCAL_DEFAULTS:
                setattr(self, name, value)
            self._settings.setValue(_PREFERENCES + name, value)
        if DIFFERENCE_COLOURS_FIELD in changed:
            self.difference_colours_changed.emit(self.difference_colours)
        self.changed.emit(frozenset(changed))

    def restore(self, names):
        """Restore the defaults for the selected preferences page."""
        defaults = ViewSettings()
        self.update(**{name: _LOCAL_DEFAULTS[name] if name in _LOCAL_DEFAULTS else getattr(defaults, name)
                       for name in names})

    def construct_section_expanded(self, section, default):
        """Restore the open state of a Construct section on this Mac."""
        return self._read(f"construct_sections/{section}", default)

    def save_construct_section(self, section, expanded):
        """Keep a Construct section's open state for the next window."""
        self._settings.setValue(f"{_PREFERENCES}construct_sections/{section}", expanded)

    def column_widths(self, view):
        """Return the widths explicitly chosen for an interactive view."""
        values = self._settings.value(f"{_PREFERENCES}column_widths/{view}", [], type=list)
        try:
            widths = tuple(int(value) for value in values)
        except (TypeError, ValueError):
            return ()
        return widths if all(width > 0 for width in widths) else ()

    def save_column_widths(self, view, widths):
        """Remember one view's column widths on this Mac."""
        self._settings.setValue(f"{_PREFERENCES}column_widths/{view}", list(widths))

    def clear_column_widths(self, view):
        """Let this view use its default column widths again."""
        self._settings.remove(f"{_PREFERENCES}column_widths/{view}")
