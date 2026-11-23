"""Photogrammetry: the points file, matching them to the LLP stickers, and their use in the adjustment."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.registration.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    load_photogrammetry,
    parse_photogrammetry_text,
    photogrammetry_path,
    save_photogrammetry,
)

# ---------------------------------------------------------------- the points file


def test_points_file_round_trip(tmp_path):
    ps = PhotoSet([
        PhotoPoint("CODE12", (1.0, 2.0, 3.0)),
        PhotoPoint("P7", (4.0, 5.0, 6.0), sigma_mm=0.15, note="near the edge"),
        PhotoPoint("P8", (7.0, 8.0, 9.0), use=False,
                   covariance=((0.04, 0.001, 0.0), (0.001, 0.02, 0.0), (0.0, 0.0, 0.09))),
    ], sigma_mm=0.2)
    path = save_photogrammetry(tmp_path, ps)
    assert path == photogrammetry_path(tmp_path) == tmp_path / "registration" / "photogrammetry.json"
    doc = json.loads(path.read_text())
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
