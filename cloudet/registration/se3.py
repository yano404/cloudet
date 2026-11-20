"""Small rigid-transform helpers for registration (NumPy, float64).

Transforms are 4×4 homogeneous matrices acting on column vectors:
``[x'; 1] = T @ [x; 1]``. A *twist* ``xi = (omega, t)`` (rotation vector in
rad, then translation in mm) is a small correction applied on the left,
about an origin ``o``::

    x  ->  Exp(omega) @ (x - o) + o + t

so ``x + omega × (x - o) + t`` to first order. The origin matters: the same
physical correction has a different ``t`` about a different origin, and
information matrices change with it (see :func:`shift_information`).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "apply",
    "make_transform",
    "shift_information",
    "skew",
    "so3_exp",
    "so3_log",
    "translate",
    "twist_retract",
]


def skew(v) -> np.ndarray:
    """``skew(a) @ b == cross(a, b)``."""
    x, y, z = (float(c) for c in v)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(omega) -> np.ndarray:
    """Rotation matrix for rotation vector ``omega`` (rad)."""
    w = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    a = np.sin(theta) / theta
    b = (1.0 - np.cos(theta)) / theta**2
    return np.eye(3) + a * K + b * K @ K


def so3_log(R) -> np.ndarray:
    """Rotation vector (rad) of rotation matrix ``R`` (angle < pi)."""
    R = np.asarray(R, dtype=np.float64)
    cos_t = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-8:
        return 0.5 * v
    if np.pi - theta < 1e-6:
        raise ValueError("rotation angle too close to pi for a small-angle log")
    return theta / (2.0 * np.sin(theta)) * v


def make_transform(R=None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=np.float64)
    if t is not None:
        T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def translate(offset) -> np.ndarray:
    """``x -> x + offset``."""
    return make_transform(t=offset)


def apply(T, points) -> np.ndarray:
    """Apply 4×4 ``T`` to ``(..., 3)`` points."""
    P = np.asarray(points, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    return P @ T[:3, :3].T + T[:3, 3]


def twist_retract(xi, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4×4 transform of twist ``xi = (omega, t)`` applied about ``origin``."""
    xi = np.asarray(xi, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    R = so3_exp(xi[:3])
    return make_transform(R, o - R @ o + xi[3:])


def shift_information(H, from_origin, to_origin) -> np.ndarray:
    """Re-express a 6×6 twist information matrix about another origin.

    About origin ``a`` a correction is ``(omega, t_a)``; about ``b`` the same
    motion is ``(omega, t_a - skew(b - a) @ omega)``. The quadratic form
    ``xi^T H xi`` is preserved.
    """
    d = np.asarray(to_origin, dtype=np.float64) - np.asarray(from_origin, dtype=np.float64)
    A_inv = np.eye(6)
    A_inv[3:, :3] = skew(d)
    H = np.asarray(H, dtype=np.float64)
    return A_inv.T @ H @ A_inv
