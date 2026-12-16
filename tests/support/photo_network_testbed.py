"""A synthetic photo network with known scan and photo poses."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.photo_matches import Similarity
from cloudet.core.se3 import so3_exp
from cloudet.data.scans import Scan, ScanSet
from cloudet.register.adjust import PhotoObservations
from cloudet.data.markers import MarkerSet, Observation
from cloudet.core.se3 import apply, make_transform
from cloudet.data.settings import RegistrationParams
from cloudet.data.markers import save_markers
from cloudet.data.scans import save_scans


TRUE_POSES = {
    "a": np.eye(4),
    "b": make_transform(so3_exp([3e-4, -2e-4, 4e-4]), [0.3, -0.2, 0.4]),
    "c": make_transform(so3_exp([-2e-4, 4e-4, 1e-4]), [-0.5, 0.2, 0.3]),
}


TRUE_PHOTO = Similarity(so3_exp([0.4, -1.1, 2.0]), np.array([3000.0, -800.0, 1200.0]), 1.0002)


def photo_network(seed=0, photo_sigma=0.1):
    """Three scans tied only by four cones each sees (σ 0.5 mm), and ten
    stickers per scan that no other scan sees (σn 0.1, σt 0.2); the
    photogrammetry of all the stickers (σ ``photo_sigma``)."""
    rng = np.random.default_rng(seed)
    obs = []
    cones = rng.uniform(0, 2000, (4, 3))
    for sid, T in TRUE_POSES.items():
        Ti = np.linalg.inv(T)
        for k, m in enumerate(cones):
            obs.append(Observation(sid, f"T{k}", tuple(apply(Ti, (m + rng.normal(scale=0.5, size=3))[None])[0]),
                                   sigma_mm=0.5))
    stickers = {}
    base = {"a": 0.0, "b": 700.0, "c": 1400.0}
    for sid, T in TRUE_POSES.items():
        Ti = np.linalg.inv(T)
        for k in range(10):
            m = np.array([base[sid] + rng.uniform(0, 600), rng.uniform(0, 2000), rng.uniform(0, 1500)])
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            name = f"S{sid}{k}"
            stickers[name] = m
            e = n * 0.1 * rng.normal() + 0.2 * (lambda v: v - n * (v @ n))(rng.normal(size=3))
            x = apply(Ti, (m + e)[None])[0]
            ns = Ti[:3, :3] @ n
            obs.append(Observation(sid, name, tuple(x), kind="sticker", normal=tuple(ns), offset_mm=0.3,
                                   face_xyz=tuple(x - 0.3 * ns), sigma_n_mm=0.1, sigma_t_mm=0.2))
    inv = TRUE_PHOTO.inverse()
    names = sorted(stickers)
    xyz = np.array([inv.apply(stickers[m]) + rng.normal(scale=photo_sigma, size=3) for m in names])
    scans = ScanSet([Scan(s, f"{s}.ply", fixed=(s == "a")) for s in TRUE_POSES])
    return scans, MarkerSet(obs), names, xyz


def photo_observations(names, xyz, *, sigma=0.1, fixed_scale=False, initial=None):
    rng = np.random.default_rng(1)
    if initial is None:  # roughly known, from the matching
        initial = Similarity(so3_exp(rng.normal(size=3) * 1e-3) @ TRUE_PHOTO.rotation,
                             TRUE_PHOTO.translation + rng.normal(size=3), 1.0 if fixed_scale else 1.0)
    return PhotoObservations(
        names=tuple(f"P{m}" for m in names), markers=tuple(names), xyz=xyz,
        covariance=np.kron(np.eye(len(names)), sigma**2 * np.eye(3)), initial=initial, fixed_scale=fixed_scale,
    )


PHOTO_SETTINGS = RegistrationParams(use_edges=False, variance_components=False)


def save_photo_network_markers(root, markers):
    """Save the observations before adjustment applies the sticker settings."""
    observations = [replace(row, sigma_n_mm=None, sigma_t_mm=None) if row.kind == "sticker" else row
                    for row in markers.observations]
    save_markers(root, replace(markers, observations=observations))


def write_photo_network(tmp_path):
    scans, markers, names, xyz = photo_network()
    save_scans(tmp_path, scans)
    save_photo_network_markers(tmp_path, markers)
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(f"P{k:02d}", tuple(p)) for k, p in enumerate(xyz)], sigma_mm=0.1))
    truth = {f"P{k:02d}": m for k, m in enumerate(names)}
    return tmp_path, truth
