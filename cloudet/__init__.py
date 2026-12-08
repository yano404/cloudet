"""cloudet: detector positioning from 3D point clouds.

Units are millimetres throughout (FARO export convention).
"""

from cloudet.core.plane import (
    Plane,
    FitResult,
    fit_plane_lsq,
    ransac_plane,
    robust_fit_plane,
    residual_stats,
    mad_sigma,
)
from cloudet.data.cloud_conversion import text_xyz_to_ply
from cloudet.core.plyio import read_ply_xyz, write_ply_xyz

__all__ = [
    "Plane",
    "FitResult",
    "fit_plane_lsq",
    "ransac_plane",
    "robust_fit_plane",
    "residual_stats",
    "mad_sigma",
    "read_ply_xyz",
    "write_ply_xyz",
    "text_xyz_to_ply",
]

__version__ = "0.1.0"
