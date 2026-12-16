from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.formats import MARKERS, store_payload
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.register.adjustment_types import UndeterminedScans
from cloudet.register.observation_history import replay_observation_choice
from cloudet.register.reference_history import replay_probe_values
from cloudet.register.registration_serialization import save_registration
from cloudet.register.results import adjust_project
from tests.support.overlap_testbed import OVERLAP_SETTINGS, keep_stickers, project, project_with_stickers, unadjusted_copy
from tests.support.project_records import read_project_json, write_project_record


def test_settings_supply_sticker_sigmas(project, tmp_path):
    """Stickers are weighted with the sigmas of the settings."""

    root = project_with_stickers(project, tmp_path)
    p = replace(OVERLAP_SETTINGS, variance_components=False, sticker_sigma_normal_mm=0.12, sticker_sigma_tangent_mm=0.33)
    res = adjust_project(root, p, save=False)
    got = {(o.scan, o.marker): (o.sigma_normal_mm, o.sigma_tangent_mm) for o in res.adjustment.observations}
    assert set(got.values()) == {(0.12, 0.33)}


@pytest.mark.parametrize("section", ["observations", "retired_stickers"])
@pytest.mark.parametrize("fields", [
    {"sigma_n_mm": .03}, {"sigma_t_mm": .3}, {"sigma_n_mm": .03, "sigma_t_mm": .3},
    {"sigma_n_mm": None}, {"sigma_t_mm": None}, {"sigma_n_mm": .10, "sigma_t_mm": .21},
])
def test_stored_sticker_directional_sigmas_are_refused(project, tmp_path, section, fields):
    root = project_with_stickers(project, tmp_path)
    path = root / "registration" / "markers.json"
    doc = read_project_json(path)
    first = doc["observations"][0]
    key = "sticker", first["scan"], first["marker"]
    if section == "observations":
        first.update(fields)
    else:
        doc[section] = [{**first, **fields}]
    reason = rf"{section}\[0\]: sticker sigma_n_mm and sigma_t_mm"
    before = path.read_bytes()
    with pytest.raises(ValueError, match=reason):
        store_payload(path, MARKERS, doc, root=root)
    assert path.read_bytes() == before
    write_project_record(path, MARKERS, doc)
    raw = path.read_bytes()
    seed = record_operation(PROJECT_SEED, values={"register": {MARKERS.name: doc}})
    history = OperationHistory((seed,))
    for read in (lambda: load_markers(root), lambda: adjust_project(root, OVERLAP_SETTINGS),
                 lambda: replay_observation_choice(history, key), lambda: replay_probe_values(history, ("probe",))):
        with pytest.raises(ValueError, match=reason):
            read()
    assert path.read_bytes() == raw and not transforms_path(root).exists()


def test_adjustment_applies_sticker_sigmas_in_memory_without_saving_them(project, tmp_path):
    root = project_with_stickers(project, tmp_path)
    path = root / "registration" / "markers.json"
    before = path.read_bytes()
    inputs = adjustment_inputs(root, OVERLAP_SETTINGS)
    assert {(row.sigma_n_mm, row.sigma_t_mm) for row in inputs.markers.used()} == {(.10, .21)}
    with pytest.raises(ValueError, match="sticker sigma_n_mm and sigma_t_mm"):
        save_markers(root, inputs.markers)
    assert path.read_bytes() == before
    assert {(row.sigma_n_mm, row.sigma_t_mm) for row in load_markers(root).used()} == {(None, None)}


def test_cone_directional_sigmas_and_sticker_scalar_sigma_round_trip(tmp_path):
    cone = Observation("a", "Cone", (1., 2., 3.), normal=(1., 0., 0.), sigma_n_mm=.3, sigma_t_mm=.5)
    sticker = Observation("a", "Sticker", (1.2, 2., 3.), kind="sticker", normal=(1., 0., 0.),
                          face_xyz=(1., 2., 3.), offset_mm=.2, sigma_mm=.7)
    save_markers(tmp_path, MarkerSet([cone, sticker]))
    saved_cone, saved_sticker = load_markers(tmp_path).observations
    assert (saved_cone.sigma_n_mm, saved_cone.sigma_t_mm) == (.3, .5)
    assert saved_sticker.sigma_mm == .7 and saved_sticker.use


@pytest.mark.parametrize("hold_n, hold_t", [(False, False), (True, False), (False, True), (True, True)])
def test_noise_parts_can_be_held_separately(project, tmp_path, hold_n, hold_t):
    """Each part of the sticker noise is held or estimated."""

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

    root = project_with_scan_connected_only_by_edges
    with pytest.raises(UndeterminedScans) as error:
        adjust_project(root, replace(OVERLAP_SETTINGS, use_edges=False))
    assert error.value.scans == ("c",)
    assert not transforms_path(root).exists()


def test_saved_fit_omits_excluded_scan(project_with_scan_connected_only_by_edges):
    """Saved adjustment omits excluded scan."""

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
