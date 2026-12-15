from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.core.se3 import make_transform, so3_exp
from cloudet.data.formats import MATCHES, PHOTOGRAMMETRY
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.records import read_record
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_path
from cloudet.data.photo_matches import load_matches, matches_path
from cloudet.data.settings import RegistrationParams
from cloudet.register.registration_serialization import save_registration
from cloudet.register.results import adjust_project
from tests.support.project_records import read_project_json
from tests.support.photo_network_testbed import write_photo_network


@pytest.fixture
def project_folder(tmp_path):
    return tmp_path / "project"


@pytest.fixture
def photo_import(project_folder, capsys):
    root, truth = write_photo_network(project_folder)
    points = load_photogrammetry(root).points
    photogrammetry_path(root).unlink()
    csv = project_folder.parent / "photo.csv"
    csv.write_text("name,x,y,z,sigma_mm\n" + "".join(
        f"{point.name},{point.xyz[0] / 1000},{point.xyz[1] / 1000},{point.xyz[2] / 1000},0.1\n"
        for point in points
    ))
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 0
    capsys.readouterr()
    assert main(["photogrammetry", str(root), "import", str(csv), "--units", "m"]) == 0
    return root, truth, points, capsys.readouterr().out


def test_cli_import_converts_metres(photo_import):
    root, _, points, message = photo_import
    assert "30 points (m), all with their own sigma" in message
    assert load_photogrammetry(root).points[0].xyz[0] == pytest.approx(points[0].xyz[0])


def test_photo_import_cites_its_operation(photo_import):
    root, _, _, _ = photo_import
    action = read_operation_history(root).operations[-1]
    assert action.kind == "register.photo.import"
    assert action.values["file"] == "photo.csv"
    document = read_record(photogrammetry_path(root), PHOTOGRAMMETRY)
    assert any(entry.get("operation") == action.identity for entry in document["inputs"])


@pytest.fixture
def photo_match(photo_import, capsys):
    root, truth, _, _ = photo_import
    assert main(["photogrammetry", str(root), "match"]) == 0
    return root, truth, capsys.readouterr().out


def test_cli_matches_the_imported_points(photo_match):
    root, truth, message = photo_match
    assert "30 matched" in message
    assert {pair.photo: pair.marker for pair in load_matches(root).pairs} == truth


def test_saved_match_cites_its_operation(photo_match):
    root, _, _ = photo_match
    action = read_operation_history(root).operations[-1]
    assert action.kind == "register.match.compute"
    assert any(entry.get("operation") == action.identity for entry in read_record(matches_path(root), MATCHES)["inputs"])


@pytest.fixture
def photo_adjustment(photo_match, capsys):
    root, truth, _ = photo_match
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 0
    return root, truth, capsys.readouterr().out


def test_adjust_uses_matched_photo_points(photo_adjustment):
    """Cli adjust uses the matched photogrammetry."""
    _, _, message = photo_adjustment
    assert "photogrammetry" in message and "scale" in message


@pytest.fixture
def fixed_photo_match(photo_adjustment):
    root, truth, _ = photo_adjustment
    hand = [f"{marker}={photo}" for photo, marker in list(truth.items())[:3]]
    assert main(["photogrammetry", str(root), "match", "--pair", *hand]) == 0
    return root, hand


def test_manual_pairs_are_fixed(fixed_photo_match):
    """Cli matches manually named pairs as fixed."""
    root, hand = fixed_photo_match
    assert {(pair.marker, pair.photo) for pair in load_matches(root).pairs if pair.fixed} == {
        tuple(pair.split("=")) for pair in hand
    }


def test_refuses_unknown_sticker_pair(fixed_photo_match, capsys):
    """Cli refuses a pair with an unknown sticker."""
    root, _ = fixed_photo_match
    assert main(["photogrammetry", str(root), "match", "--pair", "nope=P00", "a=b", "c=d"]) == 1
    assert "nope" in capsys.readouterr().err


def test_report_does_not_edit_registration(project_folder, capsys):
    """Describe the saved registration without changing it."""
    root, _truth = write_photo_network(project_folder)
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 0
    tf = root / "registration" / "transforms.json"
    before = (tf.read_text(), tf.stat().st_mtime_ns)
    out = project_folder.parent / "report.txt"
    assert main(["register", str(root), "--report", str(out)]) == 0
    assert (tf.read_text(), tf.stat().st_mtime_ns) == before
    text = out.read_text()
    for section in ("Circles not exported", "Variance factors", "Scan pose", "Edges", "Sticker residuals",
                    "Leave one sticker out", "Sticker-only"):
        assert section in text, section
    doc = read_project_json(out.with_suffix(".json"))
    assert {"not_exported", "classes", "scans", "edges", "sticker_rms_um", "loo", "sticker_only_vs_cones_edges"} <= set(doc)
    assert doc["common_stickers"] == 0  # every sticker of this network is seen by one scan only
    assert main(["register", str(project_folder.parent / "missing"), "--report", str(out)]) == 1
    capsys.readouterr()


def test_report_uses_saved_sticker_sigma(photo_match):
    root, _, _ = photo_match
    command = ["register", str(root), "--no-edges", "--sticker-sigma-normal"]
    assert main([*command, "0.07", "--adjust-only"]) == 0
    out = root.parent / "report.txt"
    assert main([*command, "0.70", "--report", str(out)]) == 0
    report = read_project_json(out.with_suffix(".json"))
    normal = report["classes"]["markers:sticker:normal"]
    assert normal["sigma_est_mm"] == pytest.approx(0.07 / normal["weight_scale"] ** 0.5)


def test_sticker_rms_respects_reference_axes(project_folder):
    rotation = so3_exp([0., np.pi / 2, 0.])
    scans = ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")])
    normal = np.array([0., 0., 1.])
    points = np.array([[0., 0., 0.], [100., 0., 0.], [0., 100., 0.], [100., 100., 0.]])
    offset_mm = 0.3
    observations = []
    for index, point in enumerate(points):
        name = f"S{index}"
        for scan, axes in (("a", np.eye(3)), ("b", rotation.T)):
            observations.append(Observation(scan, name, tuple(axes @ point), kind="sticker", normal=tuple(axes @ normal),
                                            offset_mm=offset_mm, face_xyz=tuple(axes @ (point - offset_mm * normal))))
    save_scans(project_folder, scans)
    save_markers(project_folder, MarkerSet(observations))
    result = adjust_project(project_folder, RegistrationParams(use_edges=False, variance_components=False))
    reference = replace(result.adjustment, transforms={"a": np.eye(4), "b": make_transform(rotation, [0, 0, 0.1])})
    save_registration(project_folder, replace(result, adjustment=reference), name="cones_edges")
    report = project_folder.parent / "report.txt"
    assert main(["register", str(project_folder), "--report", str(report)]) == 0
    pair, = read_project_json(report.with_suffix(".json"))["sticker_only_vs_cones_edges"]
    assert (pair["normal_rms_um"], pair["tangent_rms_um"]) == pytest.approx((100, 0), abs=1e-6)


def test_report_protects_unrelated_companion(project_folder, capsys):
    """Registration report preserves both outputs when its companion is unrelated."""
    project, _ = write_photo_network(project_folder)
    assert main(["register", str(project), "--adjust-only", "--no-edges"]) == 0
    report = project_folder.parent / "report.txt"
    command = ["register", str(project), "--report", str(report)]
    assert main(command) == 0
    before = report.read_bytes()
    companion = report.with_suffix(".json")
    unrelated = b'{"unrelated":"keep"}'
    companion.write_bytes(unrelated)

    assert main(command) == 1

    assert report.read_bytes() == before
    assert companion.read_bytes() == unrelated
