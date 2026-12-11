from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import pytest
from cloudet.data.photo_tables import (
    describe_photogrammetry,
    parse_photogrammetry_text,
    photogrammetry_warnings,
    read_photogrammetry_csv,
)
from cloudet.data.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    load_photogrammetry,
    photogrammetry_path,
    save_photogrammetry,
)
from support import read_project_json


def test_points_file_round_trip(tmp_path):
    ps = PhotoSet([
        PhotoPoint("CODE12", (1.0, 2.0, 3.0)),
        PhotoPoint("P7", (4.0, 5.0, 6.0), sigma_mm=0.15, note="near the edge"),
        PhotoPoint("P8", (7.0, 8.0, 9.0), use=False,
                   covariance=((0.04, 0.001, 0.0), (0.001, 0.02, 0.0), (0.0, 0.0, 0.09))),
    ], sigma_mm=0.2)
    path = save_photogrammetry(tmp_path, ps)
    assert path == photogrammetry_path(tmp_path) == tmp_path / "registration" / "photogrammetry.json"
    doc = read_project_json(path)
    assert (doc["version"], doc["units"], doc["sigma_mm"]) == (1, "mm", 0.2)
    back = load_photogrammetry(tmp_path)
    assert back == ps
    assert [p.name for p in back.used()] == ["CODE12", "P7"]
    np.testing.assert_allclose(back.covariance_of(back.points[0]), 0.04 * np.eye(3))
    np.testing.assert_allclose(back.covariance_of(back.points[1]), 0.0225 * np.eye(3))
    np.testing.assert_allclose(back.covariance_of(back.points[2])[0, 1], 0.001)
    assert load_photogrammetry(tmp_path / "nothing") is None


def test_a_file_in_metres_is_read_in_mm(tmp_path):
    (tmp_path / "registration").mkdir()
    photogrammetry_path(tmp_path).write_text(json.dumps({
        "version": 1, "units": "m", "sigma_mm": 0.2,
        "points": [{"name": "A", "xyz": [1.0, 2.0, 0.5], "sigma_mm": 0.1}],
    }))
    (p,) = load_photogrammetry(tmp_path).points
    assert p.xyz == (1000.0, 2000.0, 500.0) and p.sigma_mm == 0.1  # sigmas are always mm


@pytest.mark.parametrize("bad, why", [
    ({"points": [{"name": "A", "xyz": [0, 0, 0]}, {"name": "A", "xyz": [1, 0, 0]}]}, "twice"),
    ({"points": [{"name": "A", "xyz": [0, 0]}]}, "3 values"),
    ({"points": [{"name": "A", "xyz": [0, 0, 0], "covariance": [[1, 0, 0], [0, -1, 0], [0, 0, 1]]}]}, "positive"),
    ({"units": "furlong", "points": []}, "units"),
    ({"version": 9, "points": []}, "version"),
])
def test_a_malformed_points_file_is_refused(tmp_path, bad, why):
    (tmp_path / "registration").mkdir()
    photogrammetry_path(tmp_path).write_text(json.dumps({"version": 1, "units": "mm", **bad}))
    with pytest.raises(ValueError, match=why):
        load_photogrammetry(tmp_path)


def test_points_from_csv_text_with_sigmas_use_and_note():
    text = (
        "name,x,y,z,sigma_mm,use,note\n"
        "A,1,2,3,0.1,,\n"
        "B,4,5,6,,no,scale bar\n"
    )
    a, b = parse_photogrammetry_text(text)
    assert (a.name, a.xyz, a.sigma_mm, a.use) == ("A", (1.0, 2.0, 3.0), 0.1, True)
    assert (b.sigma_mm, b.use, b.note) == (None, False, "scale bar")
    (c,) = parse_photogrammetry_text("name\tx\ty\tz\tsx\tsy\tsz\nC\t1\t2\t3\t0.1\t0.2\t0.3\n")
    np.testing.assert_allclose(np.diag(c.covariance), [0.01, 0.04, 0.09])
    (d,) = parse_photogrammetry_text("D,1.5,2.5,3.5\n", units="m")  # no header: name, x, y, z
    assert d.xyz == (1500.0, 2500.0, 3500.0)
    with pytest.raises(ValueError, match="units"):
        parse_photogrammetry_text("D,1,2,3\n", units="parsec")


REAL_HEADER = "Point Label,X,Y,Z,Sigma X,Sigma Y,Sigma Z"


EXAMPLE_CSV = os.environ.get("CLOUDET_TEST_PHOTOGRAMMETRY_CSV")


def _real_like(n=80, header=REAL_HEADER, sep=","):
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-3000, 3000, (n, 3))
    sig = rng.uniform(0.05, 0.4, (n, 3))
    rows = [sep.join([f"ZPN1L{10 + k}", *(f"{v:.3f}" for v in xyz[k]), *(f"{v:.3f}" for v in sig[k])]) for k in range(n)]
    return header.replace(",", sep) + "\n" + "\n".join(rows) + "\n", xyz, sig


def test_the_photogrammetry_header_point_label_and_sigma_x_reads_with_sigmas(tmp_path):
    """The delivered file's header (Point Label, X, Y, Z, Sigma X, Sigma Y, Sigma Z): all 80 with their own sigmas."""
    text, xyz, sig = _real_like()
    path = tmp_path / "marker_points.csv"
    path.write_text(text)
    pts = read_photogrammetry_csv(path)
    assert len(pts) == 80 and pts[0].name == "ZPN1L10"
    np.testing.assert_allclose([p.xyz for p in pts], np.round(xyz, 3))
    np.testing.assert_allclose([np.sqrt(np.diag(p.covariance)) for p in pts], np.round(sig, 3))
    assert describe_photogrammetry(pts, units="mm", default_sigma_mm=0.2) == ["80 points (mm), all with their own sigma"]


@pytest.mark.parametrize("header", [
    "Point Label,X (mm),Y (mm),Z (mm),Sigma X (mm),Sigma Y (mm),Sigma Z (mm)",
    "point-name, x [mm] , y [mm] , z [mm] ,std x,std y,std z",
    "LABEL,X,Y,Z,SD_X,SD_Y,SD_Z",
    "Point ID,X,Y,Z,σx,σy,σz",
    "Target,X,Y,Z,Std. X,Std. Y,Std. Z",
])
def test_headers_with_units_case_and_spaces_are_recognised(header):
    text, xyz, sig = _real_like(5, header)
    pts = parse_photogrammetry_text(text)
    np.testing.assert_allclose([p.xyz for p in pts], np.round(xyz, 3))
    np.testing.assert_allclose([np.sqrt(np.diag(p.covariance)) for p in pts], np.round(sig, 3))


def test_tabs_and_a_utf8_bom_read_like_commas(tmp_path):
    text, xyz, sig = _real_like(6, sep="\t")
    path = tmp_path / "points.tsv"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    pts = read_photogrammetry_csv(path)
    assert [p.name for p in pts][:2] == ["ZPN1L10", "ZPN1L11"]
    np.testing.assert_allclose([np.sqrt(np.diag(p.covariance)) for p in pts], np.round(sig, 3))
    assert [p.name for p in parse_photogrammetry_text("﻿" + text)] == [p.name for p in pts]  # pasted, BOM kept


def test_without_a_name_column_the_error_lists_the_headers_found_and_accepted():
    with pytest.raises(ValueError) as e:
        parse_photogrammetry_text("Nr.,X,Y,Z,Sigma X\n1,1,2,3,0.1\n")
    msg = str(e.value)
    assert "missing column(s): name" in msg
    assert "'Nr.', 'X', 'Y', 'Z', 'Sigma X'" in msg       # what was found
    assert "point_label" in msg and "label" in msg      # what is accepted


@pytest.mark.parametrize("text", ["", "name,x,y,z\n", ",,,\n"])
def test_empty_import_preserves_the_saved_points(tmp_path, capsys, text):
    from cloudet.cli import main
    from cloudet.data.photogrammetry import photogrammetry_path

    source = tmp_path / "points.csv"
    command = ["photogrammetry", str(tmp_path), "import", str(source)]
    source.write_text("name,x,y,z\nP1,1,2,3\n")
    assert main(command) == 0
    target = photogrammetry_path(tmp_path)
    saved = target.read_bytes()

    source.write_text(text)
    assert main(command) == 1
    assert "no photogrammetry points" in capsys.readouterr().err
    assert target.read_bytes() == saved
    assert not target.with_suffix(".json.bak").exists()


def test_replacing_imported_points_backs_up_the_previous_record(tmp_path):
    from cloudet.cli import main
    from cloudet.data.photogrammetry import photogrammetry_path

    source = tmp_path / "points.csv"
    command = ["photogrammetry", str(tmp_path), "import", str(source)]
    source.write_text("P1,1,2,3\n")
    assert main(command) == 0
    target = photogrammetry_path(tmp_path)
    saved = target.read_bytes()

    source.write_text("P2,4,5,6\n")
    assert main(command) == 0
    assert target.with_suffix(".json.bak").read_bytes() == saved
    assert load_photogrammetry(tmp_path).points[0].name == "P2"


def test_dx_is_not_taken_for_a_sigma():
    (p,) = parse_photogrammetry_text("name,x,y,z,dx,dy,dz\nA,1,2,3,0.5,0.5,0.5\n")
    assert p.covariance is None and p.sigma_mm is None


def test_points_closer_than_1_mm_are_warned_and_still_read():
    """ZBOXU15 / ZBOXR17 are two measurements of the same point, 0.17 mm apart."""
    text = (REAL_HEADER + "\n"
            "ZBOXR17,-504.799,2.845,-3507.639,0.203,0.121,0.196\n"
            "ZBOXU14,-465.088,1.012,-3532.997,0.172,0.123,0.501\n"
            "ZBOXU15,-504.927,2.805,-3507.742,0.421,0.167,0.26\n"
            "FAR,0,0,0\n")
    pts = parse_photogrammetry_text(text)
    assert len(pts) == 4
    (w,) = photogrammetry_warnings(pts)
    assert "ZBOXR17 and ZBOXU15" in w and "0.17 mm" in w
    assert photogrammetry_warnings(pts, same_point_mm=0.1) == []
    lines = describe_photogrammetry(pts, default_sigma_mm=0.2)
    assert lines[0] == "4 points, 3 with their own sigma; 1 take the default sigma (0.2 mm)"
    assert lines[1:] == [f"warning: {w}"]


def test_the_old_forms_still_read():
    text = "name,x,y,z,sx,sy,sz,use,note\nA,1,2,3,0.1,0.2,0.3,no,bar\n"
    (a,) = parse_photogrammetry_text(text)
    assert (a.name, a.xyz, a.use, a.note) == ("A", (1.0, 2.0, 3.0), False, "bar")
    np.testing.assert_allclose(np.diag(a.covariance), [0.01, 0.04, 0.09])
    (b,) = parse_photogrammetry_text("B,1,2,3\n")
    assert (b.name, b.xyz, b.covariance) == ("B", (1.0, 2.0, 3.0), None)
    (c,) = parse_photogrammetry_text("point,x_mm,y_mm,z_mm,sigma\nC,1,2,3,0.3\n")
    assert c.sigma_mm == 0.3


def test_the_delivered_file_reads_as_it_is():
    if not EXAMPLE_CSV or not Path(EXAMPLE_CSV).is_file():
        pytest.skip("no example photogrammetry file was supplied")
    pts = read_photogrammetry_csv(EXAMPLE_CSV)
    lines = describe_photogrammetry(pts, units="mm")
    # The file is updated as the survey goes on (80 points, then 90): check its form, not its count.
    assert len(pts) >= 80
    assert lines[0] == f"{len(pts)} points (mm), all with their own sigma"
    assert all("are" in line and "apart" in line for line in lines[1:])  # only two-name warnings follow
