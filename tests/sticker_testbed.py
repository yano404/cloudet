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


def _lined_sticker(spacing=0.3, step=0.1, center=(0.0, 0.0), h=0.2, noise=0.005, seed=0, half=30.0):
    """A face z=0 scanned in lines along x, ``spacing`` apart (points ``step``
    apart, in file order line by line), with a raised sticker (disc of R)."""
    rng = np.random.default_rng(seed)
    ys = np.arange(-half, half, spacing)
    xs = np.arange(-half, half, step)
    X, Y = np.meshgrid(xs, ys)                       # row = one scan line, in order
    pts = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    r = np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1])
    pts[r < STICKER_RADIUS_MM - 0.05, 2] = h
    pts += rng.normal(scale=noise, size=pts.shape)
    order = np.arange(len(pts)) * 3 + 1000           # global indices, increasing along the lines
    return pts, order
