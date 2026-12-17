"""Compare only comparable current sticker means in Register reports."""

from dataclasses import replace

import pytest

from cloudet.cli.commands import main
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.registration_files import covariance_path, load_registration, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.register import report
from cloudet.register.results import adjust_project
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
