from __future__ import annotations

import pytest
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_path
from cloudet.data.photo_matches import load_matches
from support import read_project_json
from photo_network_testbed import write_photo_network


def test_cli_imports_matches_and_adjusts_with_photogrammetry(tmp_path, capsys):
    """cloudet photogrammetry <project> import <csv> [--units] / match [--pair STICKER=POINT …],
    then cloudet register --adjust-only uses it."""
    from cloudet.cli import main

    root, truth = write_photo_network(tmp_path / "p")
    points = load_photogrammetry(root).points
    photogrammetry_path(root).unlink()
    csv = tmp_path / "photo.csv"
    csv.write_text("name,x,y,z,sigma_mm\n" + "".join(
        f"{q.name},{q.xyz[0] / 1000},{q.xyz[1] / 1000},{q.xyz[2] / 1000},0.1\n" for q in points))
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 0
    capsys.readouterr()
    assert main(["photogrammetry", str(root), "import", str(csv), "--units", "m"]) == 0
    assert "30 points (m), all with their own sigma" in capsys.readouterr().out
    assert load_photogrammetry(root).points[0].xyz[0] == pytest.approx(points[0].xyz[0])
    assert main(["photogrammetry", str(root), "match"]) == 0
    out = capsys.readouterr().out
    assert "30 matched" in out
    assert {p.photo: p.marker for p in load_matches(root).pairs} == truth
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 0
    out = capsys.readouterr().out
    assert "photogrammetry" in out and "scale" in out
    hand = [f"{m}={p}" for p, m in list(truth.items())[:3]]
    assert main(["photogrammetry", str(root), "match", "--pair", *hand]) == 0
    assert {(p.marker, p.photo) for p in load_matches(root).pairs if p.fixed} == {tuple(h.split("=")) for h in hand}
    assert main(["photogrammetry", str(root), "match", "--pair", "nope=P00", "a=b", "c=d"]) == 1
    assert "nope" in capsys.readouterr().err


def test_register_report_describes_the_saved_registration_without_changing_it(tmp_path, capsys):
    """cloudet register --report FILE: the same report at any time (classes and
    sticker sigmas, scan 1σ, edges, sticker residuals of stickers seen by 2+
    scans, leave one out, sticker-only pair poses), from the saved
    registration; nothing is recomputed or written to the project."""
    import os

    from cloudet.cli import main

    root, _truth = write_photo_network(tmp_path / "p")
    assert main(["register", str(root), "--adjust-only", "--no-edges"]) == 0
    tf = root / "registration" / "transforms.json"
    before = (tf.read_text(), os.stat(tf).st_mtime_ns)
    out = tmp_path / "report.txt"
    assert main(["register", str(root), "--report", str(out)]) == 0
    assert (tf.read_text(), os.stat(tf).st_mtime_ns) == before
    text = out.read_text()
    for section in ("Circles not exported", "Variance factors", "Scan pose", "Edges", "Sticker residuals",
                    "Leave one sticker out", "Sticker-only"):
        assert section in text, section
    doc = read_project_json(out.with_suffix(".json"))
    assert {"not_exported", "classes", "scans", "edges", "sticker_rms_um", "loo", "sticker_only_vs_cones_edges"} <= set(doc)
    assert doc["common_stickers"] == 0  # every sticker of this network is seen by one scan only
    assert main(["register", str(tmp_path / "none"), "--report", str(out)]) == 1
    capsys.readouterr()
