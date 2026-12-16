"""Report saved input metadata when a project record cannot be read."""

from math import inf, nextafter

import pytest

from cloudet.cli import main
from cloudet.data.input_versions import INPUTS
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.references import RefObservation, RefPoint, References, save_references
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.solutions import record_solution, save_solution


@pytest.mark.parametrize("contents", [b"[]", b'{"body":[]}'])
def test_reports_unreadable_index(tmp_path, capsys, contents):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True)]))
    save_solution(tmp_path, record_solution("s0001", {}, adjustment_id="saved", inputs_unknown=True))
    index = tmp_path / INPUTS["overlaps"] / "index.json"
    index.parent.mkdir(parents=True)
    index.write_bytes(contents)

    assert main(["objects", str(tmp_path)]) == 0

    report = capsys.readouterr().out
    assert "unreadable" in report and "overlaps" in report
    assert index.read_bytes() == contents


def _reference_summary(project, capsys, markers, references):
    save_scans(project, ScanSet([Scan("a", "a.ply", fixed=True)]))
    save_markers(project, MarkerSet(markers))
    save_references(project, References(references))
    assert main(["objects", str(project)]) == 0
    return next(line for line in capsys.readouterr().out.splitlines() if "cone observations" in line)


@pytest.mark.parametrize("origin", (0., 100., -20_000., 50_000.))
def test_reference_distance_is_one_micrometre(tmp_path, capsys, origin):
    edge = origin + .001
    positions = {
        "inside": (origin + .0005, origin, 0.),
        "edge": (edge, origin, 0.),
        "both axes": (origin + .0008, origin + .0008, 0.),
        "next float": (nextafter(edge, inf), origin, 0.),
        "outside": (origin + .1, origin, 0.),
    }
    markers = [Observation("a", name, (origin, origin, 0.), reading_id=name.replace(" ", "-")) for name in positions]
    readings = [RefPoint(name, observations=[RefObservation("a", xyz, reading_id=name.replace(" ", "-"))])
                for name, xyz in positions.items()]

    summary = _reference_summary(tmp_path, capsys, markers, readings)

    assert "5 cone observations; 3 are the same as here (1 µm), 2 not here or different" in summary


@pytest.mark.parametrize("reverse", (False, True))
def test_repeated_reference_rows_use_ids(tmp_path, capsys, reverse):
    first, second, third = (1., 2., 3.), (7., 8., 9.), (10., 11., 12.)
    markers = [Observation("a", "Cone", xyz, reading_id=identity)
               for identity, xyz in (("one", first), ("two", second), ("three", third))]
    readings = [RefObservation("a", xyz, reading_id=identity)
                for identity, xyz in (("one", first), ("two", second), ("different", third))]

    summary = _reference_summary(tmp_path, capsys, markers,
                                 [RefPoint("Cone", observations=readings[::-1] if reverse else readings)])

    assert "3 cone observations; 2 are the same" in summary


@pytest.mark.parametrize("reverse", (False, True))
def test_idless_references_pair_one_to_one(tmp_path, capsys, reverse):
    markers = [Observation("a", "Cone", (x, 0., 0.)) for x in (0., .0015)]
    readings = [RefObservation("a", (x, 0., 0.)) for x in (.00075, -.00075)]

    summary = _reference_summary(tmp_path, capsys, markers,
                                 [RefPoint("Cone", observations=readings[::-1] if reverse else readings)])

    assert "2 cone observations; 2 are the same" in summary


def test_changed_id_pair_is_not_rematched(tmp_path, capsys):
    first, second = (1., 2., 3.), (7., 8., 9.)
    markers = [Observation("a", "Cone", first, reading_id="one"),
               Observation("a", "Cone", second, reading_id="two")]
    readings = [RefObservation("a", second, reading_id="one"), RefObservation("a", first)]

    summary = _reference_summary(tmp_path, capsys, markers, [RefPoint("Cone", observations=readings)])

    assert "2 cone observations; 0 are the same" in summary


def test_invalid_reading_id_is_not_a_match(tmp_path, capsys):
    xyz = (1., 2., 3.)
    markers = [Observation("a", "Cone", xyz, reading_id="one")]
    readings = [RefObservation("a", xyz, reading_id=["one"])]

    summary = _reference_summary(tmp_path, capsys, markers, [RefPoint("Cone", observations=readings)])

    assert "1 cone observations; 0 are the same" in summary


def test_csv_readings_are_paired_once(tmp_path, capsys):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True)]))
    markers = [Observation("a", "Cone", (x, 0., 0.)) for x in (0., .0015, .004)]
    save_markers(tmp_path, MarkerSet(markers))
    table = tmp_path / "cones_import.csv"
    table.write_text("scan,marker,x,y,z,use,class\na,Cone,0.00075,0,0,true,cone\na,Cone,-0.00075,0,0,true,cone\n")

    assert main(["objects", str(tmp_path)]) == 0

    report = capsys.readouterr().out
    assert "cones_import.csv (no objects/references.json yet)" in report
    assert "3 cone observations; 2 are the same" in report
