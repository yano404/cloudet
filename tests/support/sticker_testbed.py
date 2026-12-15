"""Synthetic sticker measurements and project records."""

from __future__ import annotations

import numpy as np


STICKER_RADIUS_MM = 10.16


def dot_record(face_xyz, h=0.0, normal=(0.0, 0.0, 1.0), n_dot=500, **extra):
    """A circle's ``dot`` record (core.circle.marker_dot) as saved."""
    return {"face_xyz": [float(x) for x in face_xyz], "normal": [float(x) for x in normal],
            "height_mm": h, "n_dot": n_dot, "height_sigma_mm": None if h is None else 0.001,
            "n_ring": 500, "ring_rms_mm": 0.02, "ring_coverage": 1.0,
            "params": {"ring": [1.3, 2.1], "dot_radius_mm": 3.0, "slab_mm": 2.0}, **extra}


def sticker_circle(i, center, name=None, **extra):
    # dot height 0 by default: these tests are about names and selection, so
    # the marker point is the circle centre
    d = {"circle_index": i, "center": list(center), "normal": [0, 0, 1], "diameter_mm": 20.32,
         "diameter_fixed": True, "normal_offset_mm": 0.3, "dot": dot_record(center), **extra}
    if name:
        d["name"] = name
    return d


def scan_line_sticker_points(spacing=0.3, center=(0.0, 0.0), height_mm=0.2,
                             noise=0.005, seed=0, half_extent_mm=30.0):
    """A raised sticker on a face sampled every 0.1 mm along each scan line."""
    random = np.random.default_rng(seed)
    along_line_step_mm = 0.1
    y_coordinates = np.arange(-half_extent_mm, half_extent_mm, spacing)
    x_coordinates = np.arange(-half_extent_mm, half_extent_mm, along_line_step_mm)
    x_grid, y_grid = np.meshgrid(x_coordinates, y_coordinates)
    points = np.c_[x_grid.ravel(), y_grid.ravel(), np.zeros(x_grid.size)]
    radii = np.hypot(points[:, 0] - center[0], points[:, 1] - center[1])
    points[radii < STICKER_RADIUS_MM - 0.05, 2] = height_mm
    points += random.normal(scale=noise, size=points.shape)
    source_indices = np.arange(len(points)) * 3 + 1000
    return points, source_indices
