"""Compare only comparable current sticker means in Register reports."""

from dataclasses import replace
from math import sqrt

import pytest

from cloudet.cli.commands import main
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.registration_files import ACTIVE_SOLUTION, covariance_path, load_registration, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.solution_catalogue import keep_in_use
from cloudet.register import report
from cloudet.register.results import adjust_project
from cloudet.register.solution_comparison import compare_solutions
from tests.support.overlap_testbed import OVERLAP_SETTINGS, project_with_stickers


@pytest.fixture
def sticker_report(tmp_path):
    source = tmp_path / "scans"
    source.mkdir()
    save_scans(source, ScanSet([Scan(scan, f"{scan}.ply", fixed=(scan == "a")) for scan in "abc"]))
    root = project_with_stickers((source, None), tmp_path)
    settings = replace(OVERLAP_SETTINGS, use_edges=False, variance_components=False)
    adjust_project(root, settings)
    store_payload(transforms_path(root, "cones_edges"), TRANSFORMS, load_registration(root), root=root)
    return root, settings


@pytest.mark.parametrize("extra", [
    {},
    {"at_stickers_mean_norm_um": 987.6},
    {"at_stickers_mean_um": None, "at_stickers_mean_norm_um": 987.6},
    {"at_stickers_mean_um": float("inf")},
    {"at_stickers_mean_um": True},
    {"at_stickers_mean_um": 1.0, "error": "The old check could not finish."},
])
def test_report_uses_only_comparable_current_fields_and_keeps_its_raw_means(sticker_report, extra):
    root, settings = sticker_report
    original = report.registration_report(root, settings)
    means = {row["pair"]: row["at_stickers_mean_um"] for row in original["sticker_only_vs_cones_edges"]}
    previous = {"sticker_only_vs_cones_edges": [
        {"pair": "a-b", "at_stickers_mean_um": 0, "at_stickers_mean_norm_um": 987.6},
        {"pair": "a-c", **extra},
        {"pair": "old-only", "at_stickers_mean_um": 2.5},
    ]}

    compared = report.registration_report(root, settings, previous=previous)

    assert compared["sticker_only_vs_cones_edges"] == original["sticker_only_vs_cones_edges"]
    assert compared["vs_previous"] == {"a-b": {"before_um": 0, "after_um": means["a-b"]}}
    lines = [line.strip() for line in report.format_report(compared).splitlines() if "vs previous" in line]
    assert lines == [f"vs previous a-b: 0 -> {means['a-b']:.0f} um"]


def test_report_keeps_a_current_failed_pair_without_comparing_it(sticker_report, monkeypatch):
    root, settings = sticker_report
    pairs = report._sticker_only_pairs

    def include_failed_pair(*args):
        result = pairs(*args)
        return [row if row["pair"] != "b-c" else {"pair": "b-c", "n_stickers": row["n_stickers"],
                                                   "error": "The adjustment could not finish."} for row in result]

    monkeypatch.setattr(report, "_sticker_only_pairs", include_failed_pair)
    previous = {"sticker_only_vs_cones_edges": [
        {"pair": "a-b", "at_stickers_mean_um": 3.25},
        {"pair": "b-c", "at_stickers_mean_um": 7.75},
    ]}

    compared = report.registration_report(root, settings, previous=previous)

    assert compared["vs_previous"].keys() == {"a-b"}
    assert compared["vs_previous"]["a-b"]["before_um"] == 3.25
    assert {"pair": "b-c", "n_stickers": 15, "error": "The adjustment could not finish."} in compared[
        "sticker_only_vs_cones_edges"]
    formatted = report.format_report(compared)
    assert "The adjustment could not finish." in formatted and "vs previous b-c" not in formatted


def test_missing_saved_covariance_keeps_existing_report(sticker_report, tmp_path, capsys):
    root, _ = sticker_report
    output = tmp_path / "registration.txt"
    argv = ["register", str(root), "--report", str(output)]
    assert main(argv) == 0
    files = (output, output.with_suffix(".json"))
    original = tuple(path.read_bytes() for path in files)
    covariance_path(root).unlink()

    assert main(argv) == 1
    assert "covariance.npz: the saved file is missing" in capsys.readouterr().err
    assert tuple(path.read_bytes() for path in files) == original


@pytest.mark.parametrize(("normal_mm", "normal_weight", "missing", "normal_label", "tangent_label"), [
    (0.210, 4.0, None, "105 µm", "50 µm"),
    (0.21099999999999997, 4.0, None, "105 µm", "50 µm"),
    (0.211, 4.0, None, "106 µm", "50 µm"),
    (0.21100000000000002, 4.0, None, "106 µm", "50 µm"),
    (0.210, 9.679012345679013, None, "68 µm", "50 µm"),
    (0.063, 1.44, None, "52 µm", "50 µm"),
    (0.054, 0.64, None, "68 µm", "50 µm"),
    (0.210, 4.0, "normal setting", "not recorded", "50 µm"),
    (0.210, 4.0, "tangent weight", "105 µm", "not recorded"),
    (0.210, 4.0, "normal class", "not used", "50 µm"),
])
def test_saved_sticker_sigmas_agree_in_comparison_and_report(sticker_report, normal_mm, normal_weight, missing,
                                                            normal_label, tangent_label):
    root, settings = sticker_report
    normal, tangent = "markers:sticker:normal", "markers:sticker:tangent"
    document = load_registration(root)
    document["params"].update(sticker_sigma_normal_mm=0.210, sticker_sigma_tangent_mm=0.100)
    for kind in normal, tangent:
        document["classes"][kind]["weight_scale"] = 4.0
    store_payload(transforms_path(root), TRANSFORMS, document, root=root)
    recorded = keep_in_use(root)

    document["params"]["sticker_sigma_normal_mm"] = normal_mm
    document["classes"][normal]["weight_scale"] = normal_weight
    if missing == "normal setting":
        del document["params"]["sticker_sigma_normal_mm"]
    elif missing == "tangent weight":
        del document["classes"][tangent]["weight_scale"]
    elif missing == "normal class":
        del document["classes"][normal]
    store_payload(transforms_path(root), TRANSFORMS, document, root=root)

    comparison = compare_solutions(root, settings, ACTIVE_SOLUTION, recorded.id)
    assert comparison["sigmas"]["stickers normal"] == (normal_label, "105 µm")
    assert comparison["sigmas"]["stickers in face"] == (tangent_label, "50 µm")
    registered = report.registration_report(root, settings)
    classes = registered["classes"]
    if missing == "normal setting":
        assert "sigma_est_mm" not in classes[normal]
    elif missing == "normal class":
        assert normal not in classes
    else:
        assert classes[normal]["sigma_est_mm"] == normal_mm / sqrt(normal_weight)
    if missing == "tangent weight":
        assert "sigma_est_mm" not in classes[tangent]
    else:
        assert classes[tangent]["sigma_est_mm"] == 0.050
