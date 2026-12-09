"""The pose covariance a perfect photogrammetry would leave, from an adjustment's posterior.

The photogrammetry observes the sticker positions up to its similarity (rotation, translation and,
unless held, scale). Made perfect, it fixes the stickers' layout up to that similarity: the
posterior covariance C of the adjustment conditioned on ``H x = known``, where ``H`` takes the
matched stickers' position corrections and removes the similarity's directions (rank 3k − d):

    C_perfect = C − C Hᵀ (H C Hᵀ)⁺ H C

This is the limit of adjusting again with the photogrammetry's covariance → 0, without adjusting
again (no new solve, nothing re-estimated). Read only: GUI-independent.
"""

from __future__ import annotations

import numpy as np

__all__ = ["load_perfect_photogrammetry_pose", "perfect_photogrammetry_covariance"]


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def perfect_photogrammetry_covariance(adjustment) -> np.ndarray | None:
    """``C_perfect`` (same layout as ``adjustment.covariance``), or None when the adjustment uses no
    photogrammetry or fewer than three of its points are on stickers in the covariance."""
    ph = adjustment.photogrammetry
    if ph is None or not ph.covariance.size:
        return None
    names = sorted({r.marker for r in ph.residuals if r.marker in adjustment.marker_columns})
    if len(names) < 3:
        return None
    P = np.array([np.asarray(adjustment.markers[n], dtype=np.float64) for n in names])
    P = P - P.mean(axis=0)
    k = len(names)
    cols = [adjustment.marker_columns[n] + i for n in names for i in range(3)]
    blocks = [np.tile(np.eye(3), (k, 1)), np.vstack([-_skew(p) for p in P])]  # translation, rotation
    if ph.covariance.shape[0] >= 7:  # the scale is estimated too
        blocks.append(P.reshape(-1, 1))
    S = np.hstack(blocks)
    U, sv, _vt = np.linalg.svd(S, full_matrices=True)
    rank = int(np.sum(sv > 1e-9 * sv.max()))
    Q = U[:, rank:]  # the layout's directions the similarity does not reach
    C = np.asarray(adjustment.covariance, dtype=np.float64)
    H = np.zeros((Q.shape[1], C.shape[0]))
    H[:, cols] = Q.T
    HC = H @ C
    out = C - HC.T @ np.linalg.pinv(HC @ H.T) @ HC
    return 0.5 * (out + out.T)


def load_perfect_photogrammetry_pose(root, reg: dict, pose):
    """The perfect-photogrammetry pose covariance saved with the registration ``reg`` (transforms.json's
    document; ``pose``: its PoseCovariance, for the transforms), or ``(None, why)``. Nothing is adjusted."""
    from pathlib import Path

    from cloudet.data.pose_files import pose_from_covariance_archive
    from cloudet.data.registration_files import perfect_photogrammetry_path

    path = perfect_photogrammetry_path(Path(root))
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "adjustment_id" not in archive.files or str(archive["adjustment_id"]) != str(reg.get("adjustment_id")):
                return None, "the saved covariance is of another registration (adjust again)"
            perfect = pose_from_covariance_archive(reg, archive, path.name)
            if perfect.scan_columns != pose.scan_columns:
                raise ValueError("its scan columns differ from the adjustment")
            return perfect, ""
    except FileNotFoundError:
        return None, "its covariance was not saved with the registration (adjust again)"
    except (OSError, ValueError) as error:
        return None, f"the saved covariance cannot be used: {error}"
