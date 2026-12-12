"""Local plot state for the face selected in Review."""

from dataclasses import dataclass, field

import numpy as np

from cloudet.register.face_sections import line_extent, point_section, step_line

HEIGHT_EXAGGERATION = 100  # Ratio of height to in-plane distance in the local 3D view.
SECTION_BAND_MM = 1.0  # Default half-width of each section's point selection.
SECTION_MEDIAN_MM = 5.0  # Default moving median window along a section.
SECTION_LINE_VERTICES = 40  # Vertices used to trace a section line on the registered face.


@dataclass
class ReviewData:
    """Keep plot choices and the calculated face independent of the widgets."""

    face: object = None
    gaps: dict = field(default_factory=dict)
    scan_ids: tuple = ()
    transforms: dict = field(default_factory=dict)
    focus: str | None = None
    cross_u: float = 0.0
    cross_v: float = 0.0
    map_mode: str = "scans"
    band_mm: float = SECTION_BAND_MM
    smooth_mm: float = SECTION_MEDIAN_MM
    k: int = HEIGHT_EXAGGERATION
    plane_step_um: float | None = None
    show_planes: bool = True
    show_bins: bool = False
    to_world: object = None
    legend: tuple | None = None
    only: str | None = None

    def show(self, face, gaps, scans, transforms, to_world, *, legend=None, focus=None):
        """Set a face and put the sections through the point that seeded it."""
        self.face = face
        self.gaps = dict(gaps)
        self.scan_ids = tuple(scans)
        self.transforms = dict(transforms)
        self.to_world = to_world
        self.focus = focus if focus in self.gaps else None
        self.only = None
        self.legend = legend
        if face is None:
            self.cross_u = self.cross_v = 0.0
            return
        offset = np.asarray(face.seed, dtype=np.float64) - face.origin
        self.cross_u, self.cross_v = float(offset @ face.u), float(offset @ face.v)

    def shown(self):
        """Return the scan labels in display order."""
        return self.scan_ids

    def drawn_gaps(self):
        """Return the computed gaps in display order."""
        return [self.gaps[scan] for scan in self.scan_ids if scan in self.gaps and (self.only is None or scan == self.only)]

    def zoom_gaps(self):
        """Return the gaps that have points to draw in 3D."""
        return [gap for gap in self.drawn_gaps() if len(gap.uvh)]

    def source_label(self, key):
        """Name a displayed source using its legend when one was supplied."""
        if self.legend is not None:
            entry = next((row for row in self.legend[2] if row.scan == key), None)
            if entry is not None:
                return entry.label or key
        return key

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
        return point_section(self.face, self.drawn_gaps(), along=along, at_mm=at,
                             band_mm=self.band_mm, smooth_mm=self.smooth_mm)

    def line_ends(self, along):
        """Find the local bounds of one of the crosshair's lines."""
        at = self.cross_v if along == "u" else self.cross_u
        start, end = line_extent(self.face, along, at)
        return ((start, at), (end, at)) if along == "u" else ((at, start), (at, end))

    def section_lines(self):
        """Trace the sections on the registered plane or cylindrical surface."""
        if self.face is None or self.to_world is None:
            return []
        lines = []
        for axis in ("u", "v"):
            start, end = self.line_ends(axis)
            local = np.linspace(start, end, SECTION_LINE_VERTICES)
            lines.append(np.array([self.to_world(u, v) for u, v in local]))
        return lines
