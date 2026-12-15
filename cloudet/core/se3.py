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
    "adjoint_of",
    "apply",
    "information_rank",
    "make_transform",
    "pose_from_shifted_frames",
    "pose_in_shifted_frames",
    "relative_pose_residual",
    "rotate_point_blocks",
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
    """Build a homogeneous transform, with identity rotation and zero offset by default."""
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
    return transform_rows(T, P)


def transform_rows(source_to_target, points):
    """Map point rows from the source frame to the target frame."""
    return points @ source_to_target[:3, :3].T + source_to_target[:3, 3]


def transform_point(source_to_target, point):
    """Map one column point from the source frame to the target frame."""
    return source_to_target[:3, :3] @ point + source_to_target[:3, 3]


def rotate_vector(source_to_target, vector):
    """Map a direction or column vectors between frames, without translation."""
    return source_to_target[:3, :3] @ vector


def untransform_rows(source_to_target, points):
    """Map point rows in the target frame back to the source frame."""
    return (points - source_to_target[:3, 3]) @ source_to_target[:3, :3]


def inverse_transform(source_to_target):
    """Invert a homogeneous transform with the same general inverse as its callers."""
    return np.linalg.inv(source_to_target)


def transform_similarity_rows(photo_to_target, points):
    """Apply a photogrammetry similarity to point rows, scaling before rotating."""
    x = np.asarray(points, dtype=np.float64)
    return photo_to_target.scale * x @ photo_to_target.rotation.T + photo_to_target.translation


def rotate_scaled_covariance(rotation, covariance, scale):
    """Carry a point covariance through a scaled rotation between frames."""
    return scale ** 2 * rotation @ covariance @ rotation.T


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


# --------------------------------------------------------------------------- frames, origins and twists
#
# An adjustment solves about an origin o: every frame (each scan's exported one and the common one) is
# shifted by −o, so coordinates of a few metres do not mix rotation and translation. A twist is taken
# about the origin of the frame it is expressed in. The names say which way each conversion goes.


def pose_in_shifted_frames(T, o) -> np.ndarray:
    """A transform between two frames (exported → common) re-expressed between the same frames both
    shifted by −o (as the adjustment solves): ``translate(−o) @ T @ translate(o)``."""
    return translate(-np.asarray(o, dtype=np.float64)) @ np.asarray(T, dtype=np.float64) @ translate(o)


def pose_from_shifted_frames(T_shifted, o) -> np.ndarray:
    """The inverse of :func:`pose_in_shifted_frames`: back to the frames themselves."""
    return translate(o) @ np.asarray(T_shifted, dtype=np.float64) @ translate(-np.asarray(o, dtype=np.float64))


def adjoint_of(M) -> np.ndarray:
    """6×6 adjoint of transform M on twists (omega, t): a twist ξ applied on the left in M's source
    frame is ``adjoint_of(M) @ ξ`` in its target frame (the twist of ``M exp(ξ) M⁻¹``)."""
    M = np.asarray(M, dtype=np.float64)
    R, p = M[:3, :3], M[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def relative_pose_residual(Ti, Tij, Tj) -> np.ndarray:
    """The twist ``log(Tj⁻¹ Ti Tij⁻¹)``: where scan i lies in scan j's frame (``Tj⁻¹ Ti``) against the
    measured ``Tij``, expressed in scan j's (exported) frame. A motion of every scan together leaves it
    as it is: the reference frame does not weigh it."""
    E = np.linalg.inv(np.asarray(Tj, dtype=np.float64)) @ np.asarray(Ti, dtype=np.float64) @ np.linalg.inv(
        np.asarray(Tij, dtype=np.float64))
    return np.concatenate([so3_log(E[:3, :3]), E[:3, 3]])


def rotate_point_blocks(M, R) -> np.ndarray:
    """``B M Bᵀ`` with B = blockdiag(R, R, …): a 3N×3N matrix over N points turned by R."""
    M = np.asarray(M, dtype=np.float64)
    n = M.shape[0] // 3
    T = M.reshape(n, 3, n, 3)
    return np.einsum("ab,ibjc,dc->iajd", R, T, R).reshape(M.shape)


def _block_rank(H) -> int:
    w = np.linalg.eigvalsh(H)
    top = float(w.max()) if w.size else 0.0
    return int(np.sum(w > top * 1e-9)) if top > 0 else 0


def information_rank(H) -> int:
    """Rank of a twist information matrix, independent of its origin.

    Counted as translation block + rotation after eliminating translation;
    both are unchanged by :func:`shift_information`, unlike the eigenvalue
    spread of the full matrix far from the data.
    """
    Hrr, Hrt, Htt = H[:3, :3], H[:3, 3:], H[3:, 3:]
    schur = Hrr - Hrt @ np.linalg.pinv(Htt, rcond=1e-9, hermitian=True) @ Hrt.T
    return _block_rank(Htt) + _block_rank(0.5 * (schur + schur.T))
