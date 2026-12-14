"""The rim fit's and Detect's sticker centres against photogrammetry."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.settings import RegistrationParams
from cloudet.register.centres import compare_centres, format_comparison
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.register.photo_matching import match_project
from cloudet.register.report import centre_differences, registration_report
from cloudet.register.results import adjust_project

from tests.support.photo_network_testbed import TRUE_POSES, write_photo_network

PARAMS = RegistrationParams(use_edges=False, variance_components=False)


def _with_detect(root, shift):
    """markers.json with xyz_detect = xyz + shift(observation, rng)."""
    rng = np.random.default_rng(5)
    ms = load_markers(root)
    obs = [replace(o, xyz_detect=tuple(np.asarray(o.xyz) + shift(o, rng))) if o.kind == "sticker" else o
           for o in ms.observations]
    save_markers(root, MarkerSet(obs, sigma_mm=ms.sigma_mm))


def _matched(tmp_path):
    root, _truth = write_photo_network(tmp_path)
    adjust_project(root, PARAMS)
    match_project(root, PARAMS)
    return root


def _in_face(o, v):
    n = np.asarray(o.normal)
    return v - (v @ n) * n


def _unit(v):
    return v / np.linalg.norm(v)


def test_local_scatter_appears_in_scan_fit(tmp_path):
    """A centre that scatters in the face shows in the per scan fit."""
    root = _matched(tmp_path)
    _with_detect(root, lambda o, rng: _in_face(o, rng.normal(scale=0.6, size=3)))
    c = compare_centres(root, PARAMS)
    assert set(c.per_scan) == {"a", "b", "c"} and all(x["loo"] and x["n"] == 10 for x in c.per_scan.values())
    for x in c.per_scan.values():
        assert x["detect"]["face_rms_um"] > 2 * x["rim"]["face_rms_um"]
        # (a point's in-face error moves the others' fit, so their normal residuals grow too)
    assert c.common["detect"]["face_rms_um"] > 2 * c.common["rim"]["face_rms_um"]
    assert len([r for r in c.rows if r["way"] == "per scan"]) == 60
    assert not c.left_out


def test_common_shift_needs_common_frame(tmp_path):
    """A rigid fit per scan absorbs a shift all of a scan's stickers share;
    the common frame (cones + edges registration) shows it as that scan's
    mean residual.

    A shift common to a scan shows only in the common frame.
    """
    root = _matched(tmp_path)
    v = np.array([3.0, 0.0, 0.0])
    _with_detect(root, lambda o, rng: v if o.scan == "b" else np.zeros(3))
    c = compare_centres(root, PARAMS)
    for r_rim, r_det in zip(*[[r for r in c.rows if r["way"] == "per scan" and r["scan"] == "b" and r["method"] == m]
                              for m in ("rim", "detect")]):
        assert r_det["normal_um"] == pytest.approx(r_rim["normal_um"], abs=1e-3)
        assert r_det["face_um"] == pytest.approx(r_rim["face_um"], abs=1e-3)
    b = c.common_scans["b"]
    assert b["detect"]["mean_um"] > b["rim"]["mean_um"] + 1500 and b["pose_sigma_um"] > 0
    text = format_comparison(c)
    assert "Per scan" in text and "Common frame" in text and "pose 1σ" in text


@pytest.fixture
def compared_marker_centres(tmp_path):
    root = _matched(tmp_path)
    _with_detect(root, lambda observation, rng: np.zeros(3))
    return root, load_markers(root)


def test_reports_missing_detect_centres(compared_marker_centres):
    """A scan without detect centres is reported as left out."""
    root, markers = compared_marker_centres
    save_markers(root, MarkerSet([replace(row, xyz_detect=None) if row.scan == "c" else row
                                  for row in markers.observations]))
    comparison = compare_centres(root, PARAMS)
    assert "c" not in comparison.per_scan
    assert sum("no Detect centre" in notice for notice in comparison.left_out) == 10


def test_needs_both_centres(compared_marker_centres):
    """Comparison needs observations with both centres."""
    root, markers = compared_marker_centres
    save_markers(root, MarkerSet([replace(row, xyz_detect=None) for row in markers.observations]))
    with pytest.raises(ValueError, match="both centres"):
        compare_centres(root, PARAMS)


def test_report_lists_both_centres(tmp_path):
    """The report lists the two centres per scan."""
    root = _matched(tmp_path)
    _with_detect(root, lambda o, rng: 0.5 * _unit(_in_face(o, np.array([1.0, 0.0, 0.0]))) if o.marker == "Sa0" else np.zeros(3))
    d = centre_differences(load_markers(root))
    assert len(d["rows"]) == 30 and not d["missing"]
    far = [r for r in d["rows"] if r["in_face_mm"] > 0.3]
    assert [(r["scan"], r["marker"]) for r in far] == [("a", "Sa0")]
    assert far[0]["in_face_mm"] == pytest.approx(0.5)
    assert d["scans"]["a"]["max_mm"] == pytest.approx(0.5) and d["scans"]["b"]["max_mm"] == 0.0


def test_cli_compares_the_centres(tmp_path, capsys):
    from cloudet.cli import main

    root = _matched(tmp_path)
    _with_detect(root, lambda o, rng: _in_face(o, rng.normal(scale=0.3, size=3)))
    out = tmp_path / "centres.json"
    assert main(["photogrammetry", str(root), "compare-centres", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "rim:" in text and "detect:" in text
    exported = json.loads(out.read_text())
    assert exported["format"] == "cloudet.export.sticker_centres"
    doc = exported["body"]
    assert {"per_scan", "common", "rows"} <= set(doc) and len(doc["rows"]) == 60 + 60
    (root / "registration" / "photogrammetry_matches.json").unlink()
    assert main(["photogrammetry", str(root), "compare-centres"]) == 1


def test_stale_matches_block_comparison(tmp_path):
    """As Adjust: renumbered points make it refuse (Match again), not compare other points.

    Matches that no longer fit the points stop the comparison.
    """
    from cloudet.data.photogrammetry import PhotoSet, load_photogrammetry, save_photogrammetry

    root = _matched(tmp_path)
    _with_detect(root, lambda o, rng: np.zeros(3))
    ps = load_photogrammetry(root)
    names = [p.name for p in ps.points]
    shifted = [replace(p, name=names[(k + 1) % len(names)]) for k, p in enumerate(ps.points)]
    save_photogrammetry(root, PhotoSet(shifted, sigma_mm=ps.sigma_mm))
    with pytest.raises(ValueError, match="Match again"):
        compare_centres(root, PARAMS)


def test_local_comparison_survives_no_frame(compared_marker_centres):
    """Marker centre comparison keeps per scan results without a common frame."""
    root, markers = compared_marker_centres
    save_markers(root, MarkerSet([row for row in markers.observations if row.kind == "sticker"],
                                 sigma_mm=markers.sigma_mm))
    result = compare_centres(root, PARAMS)
    assert set(result.per_scan) == {"a", "b", "c"} and not result.common
    assert any(warning.startswith("common frame:") for warning in result.left_out)
    assert all(row["way"] == "per scan" for row in result.rows)


def test_local_fit_uses_photo_scale(tmp_path):
    """The per scan fit uses the photogrammetry scale."""
    from cloudet.data.photogrammetry import PhotoSet, load_photogrammetry, save_photogrammetry

    root = _matched(tmp_path)
    _with_detect(root, lambda o, rng: np.zeros(3))
    base = compare_centres(root, PARAMS)
    ps = load_photogrammetry(root)
    save_photogrammetry(root, PhotoSet([replace(p, xyz=tuple(1.01 * np.asarray(p.xyz))) for p in ps.points],
                                       sigma_mm=ps.sigma_mm))
    (root / "registration" / "photogrammetry_matches.json").unlink()
    match_project(root, PARAMS)
    scaled = compare_centres(root, PARAMS)
    assert scaled.scale == pytest.approx(base.scale / 1.01, rel=1e-4)
    for sid, x in base.per_scan.items():
        assert scaled.per_scan[sid]["rim"]["face_rms_um"] == pytest.approx(x["rim"]["face_rms_um"], rel=0.05)


def test_export_protects_saved_input(compared_marker_centres, capsys):
    """Centres export refuses a saved input."""
    from cloudet.cli import main
    from cloudet.data.markers import markers_path

    root, _ = compared_marker_centres
    destination = markers_path(root)
    previous = destination.read_bytes()

    assert main(["photogrammetry", str(root), "compare-centres", "--json", str(destination)]) == 1
    assert "outside the project records" in capsys.readouterr().err
    assert destination.read_bytes() == previous


@pytest.fixture
def unassigned_cone():
    return Observation("unassigned", "T99", (5., 10., 15.), source="markers_位置9.txt")


def test_common_frame_omits_unassigned(compared_marker_centres, unassigned_cone):
    root, markers = compared_marker_centres
    expected = compare_centres(root, PARAMS).common
    assert expected
    save_markers(root, replace(markers, observations=[*markers.observations, unassigned_cone]))

    assert compare_centres(root, PARAMS).common == expected


def test_leave_out_omits_unassigned(compared_marker_centres, unassigned_cone):
    root, markers = compared_marker_centres
    first = next(row for row in markers if row.marker == "Sa0")
    rotation, translation = TRUE_POSES["b"][:3, :3], TRUE_POSES["b"][:3, 3]
    shared = replace(first, scan="b", xyz=tuple(rotation.T @ (first.xyz - translation)),
                     normal=tuple(rotation.T @ first.normal), face_xyz=tuple(rotation.T @ (first.face_xyz - translation)),
                     xyz_detect=None)
    rows = [*markers.observations, shared]
    save_markers(root, replace(markers, observations=rows))
    expected = registration_report(root, PARAMS)["loo"]
    assert expected["n_obs"] == 2
    save_markers(root, replace(markers, observations=[*rows, unassigned_cone]))

    assert registration_report(root, PARAMS)["loo"] == expected
