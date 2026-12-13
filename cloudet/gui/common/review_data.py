"""Local plot state for the face selected in Review."""

from dataclasses import dataclass, field

import numpy as np

from cloudet.core.surface_review import SurfaceReview
from cloudet.core.surface_sections import SECTION_BAND_MM, SECTION_SMOOTH_MM, line_extent, sampled_surface_section, step_line

HEIGHT_EXAGGERATION = 100  # Ratio of height to in-plane distance in the local 3D view.
SECTION_LINE_VERTICES = 40  # Vertices used to trace a section line on the registered face.


@dataclass
class ReviewData:
    """Keep plot choices and the calculated face independent of the widgets."""

    surface: SurfaceReview | None = None
    sources: dict = field(default_factory=dict)
    focus: str | None = None
    cross_u: float = 0.0
    cross_v: float = 0.0
    map_mode: str = "scans"
    band_mm: float = SECTION_BAND_MM
    smooth_mm: float = SECTION_SMOOTH_MM
    k: int = HEIGHT_EXAGGERATION
    plane_step_um: float | None = None
    show_planes: bool = True
    show_bins: bool = False
    only: str | None = None

    @property
    def face(self):
        """Return the cells of the surface shown in both map and sections."""
        return self.surface.grid if self.surface is not None else None

    def show(self, surface: SurfaceReview | None, *, focus=None):
        """Set the surface and place its initial crosshair."""
        self.surface = surface
        self.sources = {} if surface is None else {series.key: series for series in surface.series}
        self.focus = focus if focus in self.sources else None
        self.only = None
        self.cross_u, self.cross_v = (0.0, 0.0) if surface is None else surface.frame.section_origin()

    def drawn_sources(self):
        """Return the visible sources in display order."""
        return [source for key, source in self.sources.items() if self.only is None or key == self.only]

    def zoom_sources(self):
        """Return the visible sources that have points in the local scene."""
        return [source for source in self.drawn_sources() if len(source.uvh_mm)]

    def source_label(self, key):
        """Name a source using its legend if available."""
        entry = next((row for row in self.surface.legend.entries if row.key == key), None)
        return key if entry is None else entry.label or key

    def step(self, axis, delta):
        """Move the requested section by one bin on the face."""
        if axis == "v":
            self.cross_v = step_line(self.face, "u", self.cross_v, delta)
        else:
            self.cross_u = step_line(self.face, "v", self.cross_u, delta)

    def current_section(self, along="u"):
        """Take a section along an axis at the current crosshair."""
        if self.face is None:
            return None
        at = self.cross_v if along == "u" else self.cross_u
        samples = {source.key: source.uvh_mm for source in self.drawn_sources()}
        return sampled_surface_section(self.face, samples, along=along, at_mm=at,
                             band_mm=self.band_mm, smooth_mm=self.smooth_mm)

    def line_ends(self, along):
        """Find the local bounds of one of the crosshair's lines."""
        at = self.cross_v if along == "u" else self.cross_u
        start, end = line_extent(self.face, along, at)
        return ((start, at), (end, at)) if along == "u" else ((at, start), (at, end))

    def section_lines(self):
        """Trace the sections on the registered plane or cylindrical surface."""
        if self.surface is None:
            return []
        lines = []
        for axis in ("u", "v"):
            start, end = self.line_ends(axis)
            local = np.linspace(start, end, SECTION_LINE_VERTICES)
            lines.append(np.array([self.surface.frame.to_world(u, v) for u, v in local]))
        return lines
