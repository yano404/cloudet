"""Observation networks for comparing reference frames and diagnostic tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from cloudet.cli import main
from cloudet.register.adjust import PairEdge
from tests.support.photo_network_testbed import TRUE_PHOTO, TRUE_POSES, photo_network
from cloudet.data.settings import RegistrationParams, load_settings, save_settings
from cloudet.data.markers import save_markers
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.register.photo_matching import match_project
from cloudet.register.results import adjust_project
from cloudet.data.scans import save_scans


def edges_in_known_poses(rng):
    """ICP-like edges a→b, b→c from the true poses, with a little noise."""
    out = []
    for s, t in (("a", "b"), ("b", "c")):
        Tij = np.linalg.inv(TRUE_POSES[t]) @ TRUE_POSES[s]
        noise = np.eye(4)
        noise[:3, 3] = rng.normal(scale=0.01, size=3)
        A = rng.normal(size=(6, 6))
        H = A @ A.T + np.diag([1e7, 1e7, 1e7, 1e3, 1e3, 1e3])
        out.append(PairEdge(s, t, noise @ Tij, H, information_origin=(1000.0, 1000.0, 700.0)))
    return out


def observation_case(seed=0):
    scans, markers, names, xyz = photo_network(seed)
    xyz = xyz * TRUE_PHOTO.scale  # same units as the scans: the scale can be held
    return scans, markers, names, xyz, edges_in_known_poses(np.random.default_rng(seed + 7))


HELD = RegistrationParams(use_edges=False, variance_components=False, photogrammetry_fixed_scale=True)


def saved_reference_project(root, photo_covariance=None, *, match_stickers=True):
    """``photo_covariance``: every point's 3×3 covariance (default: σ 0.1 mm in each axis)."""
    scans, markers, names, xyz, _edges_ = observation_case()
    save_scans(root, scans)
    save_markers(root, markers)
    cov = None if photo_covariance is None else tuple(map(tuple, np.asarray(photo_covariance, float)))
    save_photogrammetry(root, PhotoSet([PhotoPoint(f"P{k:02d}", tuple(p), covariance=cov) for k, p in enumerate(xyz)],
                                       sigma_mm=0.1))
    adjust_project(root, HELD)  # the stickers' frame, for matching
    if match_stickers:
        match_project(root, HELD)
    return root


@pytest.fixture
def adjusted_with_a_moved_photo_point(tmp_path, capsys):
    root = saved_reference_project(tmp_path)
    points = load_photogrammetry(root)
    bad = points.points[3]
    points = replace(points, points=[replace(point, xyz=tuple(np.asarray(point.xyz) + [1.5, 0, -1.0]))
                                     if point is bad else point for point in points.points])
    save_photogrammetry(root, points)
    settings = load_settings(root)
    settings.registration = HELD
    save_settings(root, settings)
    match_project(root, replace(HELD, photogrammetry_match_mm=5.0))
    capsys.readouterr()
    assert main(["register", str(root), "--adjust-only", "--no-edges", "--reference", "photogrammetry"]) == 0
    return root, bad.name, capsys.readouterr().out
