from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.formats import MARKERS
from tests.support.project_records import write_project_record
from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.data.registration_files import transforms_path
from tests.support.project_records import read_project_json
from tests.support.overlap_testbed import OVERLAP_SETTINGS, keep_stickers, unadjusted_copy, project_with_stickers, project


def test_settings_supply_sticker_sigmas(project, tmp_path):
    """Stickers are weighted with the sigmas of the settings."""
    from dataclasses import replace

    root = project_with_stickers(project, tmp_path)
    p = replace(OVERLAP_SETTINGS, variance_components=False, sticker_sigma_normal_mm=0.12, sticker_sigma_tangent_mm=0.33)
    res = adjust_project(root, p, save=False)
    got = {(o.scan, o.marker): (o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations}
    assert set(got.values()) == {(0.12, 0.33)}


def test_old_export_does_not_override_sigma(project, tmp_path):
    """An earlier export wrote the then-settings (0.03 / 0.3) into every
    sticker; stickers come only from the export, so the settings are the one
    source of their noise: those values are dropped on reading.

    Sticker sigmas written by an older export do not override the settings.
    """
    from dataclasses import replace

    from cloudet.data.markers import load_markers

    root = project_with_stickers(project, tmp_path)
    path = root / "registration" / "markers.json"
    doc = read_project_json(path)
    for o in doc["observations"]:
        o["sigma_n_mm"], o["sigma_t_mm"] = 0.03, 0.3
    write_project_record(path, MARKERS, doc)
    assert all(o.sigma_n_mm is None for o in load_markers(root).observations)
    p = replace(OVERLAP_SETTINGS, variance_components=False)
    res = adjust_project(root, p, save=False)
    assert {(o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations} == {(0.10, 0.21)}


@pytest.mark.parametrize("hold_n, hold_t", [(False, False), (True, False), (False, True), (True, True)])
def test_noise_parts_can_be_held_separately(project, tmp_path, hold_n, hold_t):
    """Each part of the sticker noise is held or estimated."""
    from dataclasses import replace

    root = project_with_stickers(project, tmp_path)
    p = replace(OVERLAP_SETTINGS, hold_sticker_normal=hold_n, hold_sticker_tangent=hold_t)
    cls = adjust_project(root, p, save=False).adjustment.classes
    for part, held in (("normal", hold_n), ("tangent", hold_t)):
        scale = cls[f"markers:sticker:{part}"].weight_scale
        assert (scale == 1.0) == held, (part, scale)
    # estimated from the data: noise 0.05 along the normal, 0.4 in the face
    if not hold_n:
        assert 0.03 < 0.10 / np.sqrt(cls["markers:sticker:normal"].weight_scale) < 0.08
    if not hold_t:
        assert 0.3 < 0.21 / np.sqrt(cls["markers:sticker:tangent"].weight_scale) < 0.55


@pytest.fixture
def saved_sticker_residuals(project, tmp_path):
    root = project_with_stickers(project, tmp_path)
    result = adjust_project(root, OVERLAP_SETTINGS)
    document = read_project_json(transforms_path(root))
    observation = next(row for row in result.adjustment.observations if (row.scan, row.marker) == ("b", "S003"))
    record = next(row for row in document["observations"] if (row["scan"], row["marker"]) == ("b", "S003"))
    return observation, record


def test_transforms_keep_residual_components(saved_sticker_residuals):
    """Transforms record sticker residual components."""
    observation, record = saved_sticker_residuals
    assert record["residual_normal_mm"] == pytest.approx(observation.residual_normal_mm, abs=1e-5)
    assert record["residual_tangent_mm"] == pytest.approx(observation.residual_tangent_mm, abs=1e-5)


def test_transforms_keep_residual_sigmas(saved_sticker_residuals):
    """Transforms record sticker residual uncertainties."""
    observation, record = saved_sticker_residuals
    assert (record["sigma_normal_mm"], record["sigma_tangent_mm"]) == (0.10, 0.21)
    assert record["normalized"] == pytest.approx(observation.normalized, abs=1e-3)


def test_comparison_saves_with_own_name(project, tmp_path):
    """A comparison adjustment is saved under its own name."""
    from cloudet.data.registration_files import load_registration
    from cloudet.register.registration_serialization import save_registration

    root = project_with_stickers(project, tmp_path)
    main_res = adjust_project(root, OVERLAP_SETTINGS)
    other = adjust_project(root, OVERLAP_SETTINGS, save=False)
    path = save_registration(root, other, name="cones_edges")
    assert path.name == "transforms_cones_edges.json"
    assert (root / "registration" / "covariance_cones_edges.npz").is_file()
    assert load_registration(root)["sigma0_sq"] == pytest.approx(main_res.adjustment.sigma0_sq, rel=1e-6)
    assert load_registration(root, name="cones_edges")["transforms"].keys() == {"a", "b", "c"}


def test_excluded_classes_are_omitted(project, tmp_path):
    """Kinds of observation left out are not used nor reported."""
    from dataclasses import replace

    root = project_with_stickers(project, tmp_path)
    no_edges = adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False), save=False)
    assert set(no_edges.adjustment.classes) == {"markers:sticker:normal", "markers:sticker:tangent"}
    assert no_edges.adjustment.edges == []
    assert {why for _, why in no_edges.edge_status.values()} == {"edges not used"}
    no_stickers = adjust_project(root, replace(OVERLAP_SETTINGS, use_stickers=False), save=False)
    assert set(no_stickers.adjustment.classes) == {"edges"} and no_stickers.adjustment.observations == []
    both = adjust_project(root, OVERLAP_SETTINGS)
    assert set(both.adjustment.classes) == {"markers:sticker:normal", "markers:sticker:tangent", "edges"}
    doc = load_registration(root)
    assert doc["used_observations"] == {"cones": True, "stickers": True, "edges": True, "photogrammetry": True}
    assert doc["excluded_scans"] == []


@pytest.fixture
def project_with_scan_connected_only_by_edges(project, tmp_path):
    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    keep_stickers(root, lambda observation: observation.scan != "c")
    return root


def test_undetermined_scan_is_not_saved(project_with_scan_connected_only_by_edges):
    """Adjustment names undetermined scan without writing."""
    from dataclasses import replace

    from cloudet.register.adjustment_types import UndeterminedScans

    root = project_with_scan_connected_only_by_edges
    with pytest.raises(UndeterminedScans) as error:
        adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False))
    assert error.value.scans == ("c",)
    assert not transforms_path(root).exists()


def test_saved_fit_omits_excluded_scan(project_with_scan_connected_only_by_edges):
    """Saved adjustment omits excluded scan."""
    from dataclasses import replace

    root = project_with_scan_connected_only_by_edges
    result = adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False), exclude=["c"])
    assert result.excluded == ("c",) and set(result.adjustment.transforms) == {"a", "b"}
    document = load_registration(root)
    assert document["excluded_scans"] == ["c"] and set(document["transforms"]) == {"a", "b"}
    assert document["used_observations"]["edges"] is False


def test_excluded_scan_explains_overlaps(project_with_scan_connected_only_by_edges):
    """Overlaps of excluded scan are explained."""
    root = project_with_scan_connected_only_by_edges
    result = adjust_project(root, OVERLAP_SETTINGS, exclude=["c"], save=False)
    assert {pair: reason for pair, (_, reason) in result.edge_status.items() if "c" in pair} == {
        ("a", "c"): "scan left out", ("b", "c"): "scan left out",
    }


def test_fixed_scan_cannot_be_excluded(project_with_scan_connected_only_by_edges):
    with pytest.raises(ValueError, match="fixed"):
        adjust_project(project_with_scan_connected_only_by_edges, OVERLAP_SETTINGS, exclude=["a"], save=False)
