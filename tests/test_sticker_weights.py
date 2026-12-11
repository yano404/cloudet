from __future__ import annotations

import json
import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.registration_files import load_registration
from cloudet.register.results import adjust_project
from cloudet.data.registration_files import transforms_path
from support import read_project_json
from overlap_testbed import OVERLAP_SETTINGS, keep_stickers, unadjusted_copy, project_with_stickers, project


def test_stickers_are_weighted_with_the_sigmas_of_the_settings(project, tmp_path):
    from dataclasses import replace

    root = project_with_stickers(project, tmp_path)
    p = replace(OVERLAP_SETTINGS, variance_components=False, sticker_sigma_normal_mm=0.12, sticker_sigma_tangent_mm=0.33)
    res = adjust_project(root, p, save=False)
    got = {(o.scan, o.marker): (o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations}
    assert set(got.values()) == {(0.12, 0.33)}


def test_sticker_sigmas_written_by_an_older_export_do_not_override_the_settings(project, tmp_path):
    """An earlier export wrote the then-settings (0.03 / 0.3) into every
    sticker; stickers come only from the export, so the settings are the one
    source of their noise: those values are dropped on reading."""
    from dataclasses import replace

    from cloudet.data.markers import load_markers

    root = project_with_stickers(project, tmp_path)
    path = root / "registration" / "markers.json"
    doc = read_project_json(path)
    for o in doc["observations"]:
        o["sigma_n_mm"], o["sigma_t_mm"] = 0.03, 0.3
    path.write_text(json.dumps(doc))
    assert all(o.sigma_n_mm is None for o in load_markers(root).observations)
    p = replace(OVERLAP_SETTINGS, variance_components=False)
    res = adjust_project(root, p, save=False)
    assert {(o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations} == {(0.10, 0.21)}


@pytest.mark.parametrize("hold_n, hold_t", [(False, False), (True, False), (False, True), (True, True)])
def test_each_part_of_the_sticker_noise_is_held_or_estimated(project, tmp_path, hold_n, hold_t):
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


def test_transforms_json_has_the_normal_and_tangent_residuals(project, tmp_path):
    root = project_with_stickers(project, tmp_path)
    res = adjust_project(root, OVERLAP_SETTINGS)
    doc = read_project_json(transforms_path(root))
    o = next(o for o in res.adjustment.observations if (o.scan, o.marker) == ("b", "S003"))
    d = next(d for d in doc["observations"] if (d["scan"], d["marker"]) == ("b", "S003"))
    assert d["residual_normal_mm"] == pytest.approx(o.residual_normal_mm, abs=1e-5)
    assert d["residual_tangent_mm"] == pytest.approx(o.residual_tangent_mm, abs=1e-5)
    assert (d["sigma_normal_mm"], d["sigma_tangent_mm"]) == (0.10, 0.21)
    assert d["normalized"] == pytest.approx(o.normalized, abs=1e-3)


def test_a_comparison_adjustment_is_saved_under_its_own_name(project, tmp_path):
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


def test_kinds_of_observation_left_out_are_not_used_nor_reported(project, tmp_path):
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


def test_scans_the_kinds_used_leave_undetermined_are_named_and_can_be_left_out(project, tmp_path):
    from dataclasses import replace

    from cloudet.register.adjustment_types import UndeterminedScans

    root = unadjusted_copy(project_with_stickers(project, tmp_path))
    keep_stickers(root, lambda o: o.scan != "c")  # c is linked by its edges only
    p = replace(OVERLAP_SETTINGS, use_edges=False)
    with pytest.raises(UndeterminedScans) as e:
        adjust_project(root, p)
    assert e.value.scans == ("c",)
    assert not transforms_path(root).exists()  # nothing written
    res = adjust_project(root, p, exclude=["c"])
    assert res.excluded == ("c",) and set(res.adjustment.transforms) == {"a", "b"}
    doc = load_registration(root)
    assert doc["excluded_scans"] == ["c"] and set(doc["transforms"]) == {"a", "b"}
    assert doc["used_observations"]["edges"] is False
    with_edges = adjust_project(root, OVERLAP_SETTINGS, exclude=["c"], save=False)
    assert {p: why for p, (ok, why) in with_edges.edge_status.items() if "c" in p} == {
        ("a", "c"): "scan left out", ("b", "c"): "scan left out"}
    with pytest.raises(ValueError, match="fixed"):
        adjust_project(root, OVERLAP_SETTINGS, exclude=["a"], save=False)
