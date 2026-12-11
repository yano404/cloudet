"""Photogrammetry: the points file, matching them to the LLP stickers, and their use in the adjustment."""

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


# ---------------------------------------------------------------- matching to the LLP stickers

from cloudet.data.photogrammetry import Similarity, load_matches, save_matches
from cloudet.register.photo_matching import llp_sticker_points, match_auto, match_from_pairs
from cloudet.core.se3 import so3_exp  # noqa: E402


def _layout(rng, n=150):
    """Sticker centres on five faces of a 2 m object, at least 40 mm apart."""
    faces = [(np.array([0.0, 0.0, 0.0]), np.eye(3)[[0, 1]]), (np.array([0.0, 0.0, 800.0]), np.eye(3)[[0, 1]]),
             (np.array([0.0, 0.0, 0.0]), np.eye(3)[[0, 2]]), (np.array([0.0, 1200.0, 0.0]), np.eye(3)[[0, 2]]),
             (np.array([0.0, 0.0, 0.0]), np.eye(3)[[1, 2]])]
    pts = []
    while len(pts) < n:
        o, (u, v) = faces[rng.integers(len(faces))]
        p = o + rng.uniform(0, 2000) * u * (1 if u[0] else 0.6) + rng.uniform(0, 800) * v
        if all(np.linalg.norm(p - q) > 40 for q in pts):
            pts.append(p)
    return np.array(pts)


def _photo_of(rng, llp, *, scale=1.0, keep=0.8, extra=0.2, noise=0.15):
    """Photogrammetry of ``keep`` of the stickers, in a frame of its own, with
    ``extra`` points that are not stickers; names of its own, shuffled."""
    R = so3_exp(rng.normal(size=3) * 2.0)
    t = rng.uniform(-5e4, 5e4, 3)
    seen = rng.permutation(len(llp))[: int(keep * len(llp))]
    truth = {}
    pts = []
    for k in seen:
        p = (R @ (llp[k] + rng.normal(scale=noise, size=3)) + t) * scale
        pts.append(p)
        truth[len(pts) - 1] = f"S{k:03d}"
    lo, hi = llp.min(axis=0), llp.max(axis=0)
    for _ in range(int(extra * len(llp))):
        pts.append((R @ rng.uniform(lo, hi) + t) * scale)
    order = rng.permutation(len(pts))
    photo = {f"P{i}": pts[j] for i, j in enumerate(order)}
    truth = {f"P{i}": truth[j] for i, j in enumerate(order) if j in truth}
    return photo, truth


def _llp_dict(llp, rng, drop=0.0, noise=0.15):
    keep = [k for k in range(len(llp)) if rng.random() >= drop]
    return {f"S{k:03d}": llp[k] + rng.normal(scale=noise, size=3) for k in keep}


@pytest.mark.parametrize("scale, fixed_scale", [(1.0, True), (1.0, False), (1e-3, False), (1.0003, False)])
def test_stickers_are_matched_by_their_layout_alone(scale, fixed_scale):
    """A frame of its own (large rotation and translation, metres instead of
    mm), names of its own, shuffled, 20% extra points on each side."""
    rng = np.random.default_rng(3)
    llp = _layout(rng)
    photo, truth = _photo_of(rng, llp, scale=scale)
    stickers = _llp_dict(llp, rng)
    extra_llp = {f"X{k}": p for k, p in enumerate(rng.uniform(llp.min(0), llp.max(0), (30, 3)))}
    res = match_auto({**stickers, **extra_llp}, photo, fixed_scale=fixed_scale)
    got = {p.photo: p.marker for p in res.pairs}
    assert got == {k: v for k, v in truth.items() if v in stickers}
    assert res.similarity.scale == pytest.approx(1 / scale, rel=1e-4) if not fixed_scale else res.similarity.scale == 1.0
    assert res.rms_mm < 0.4 and res.max_mm < 1.5
    assert not any("symmetric" in w for w in res.warnings)
    # an overlay that fits part of the layout with the same pairs is not "another" one
    assert res.second_matches < 0.2 * res.best_matches
    assert set(res.unmatched_photo) == set(photo) - set(got)
    assert set(res.unmatched_markers) == (set(stickers) | set(extra_llp)) - set(got.values())


def test_pairs_by_hand_must_be_one_to_one_and_not_in_a_line():
    rng = np.random.default_rng(5)
    llp = _layout(rng)
    photo, truth = _photo_of(rng, llp)
    stickers = _llp_dict(llp, rng)
    (p0, m0), (p1, m1), (p2, m2) = list(truth.items())[:3]
    with pytest.raises(ValueError, match="twice"):
        match_from_pairs(stickers, photo, [(m0, p0), (m0, p1), (m2, p2)])
    a = np.array([0.0, 0.0, 0.0])
    line = {"L0": a, "L1": a + [100.0, 0.0, 0.0], "L2": a + [200.0, 0.0, 0.0001]}
    with pytest.raises(ValueError, match="line"):
        match_from_pairs({**stickers, **line}, {**photo, **line}, [("L0", "L0"), ("L1", "L1"), ("L2", "L2")])


def test_three_pairs_given_by_hand_match_the_rest():
    rng = np.random.default_rng(5)
    llp = _layout(rng)
    photo, truth = _photo_of(rng, llp, scale=1e-3)
    stickers = _llp_dict(llp, rng)
    hand = [(m, p) for p, m in list(truth.items())[:3]]
    res = match_from_pairs(stickers, photo, hand)
    assert {p.photo: p.marker for p in res.pairs} == {k: v for k, v in truth.items() if v in stickers}
    assert {(p.marker, p.photo) for p in res.pairs if p.fixed} == set(hand)
    with pytest.raises(ValueError, match="3 pairs"):
        match_from_pairs(stickers, photo, hand[:2])


def test_a_symmetric_layout_is_warned():
    """On a regular grid many shifted overlays fit almost as well."""
    g = np.array([[x, y, 0.0] for x in range(0, 1000, 100) for y in range(0, 600, 100)], dtype=float)
    rng = np.random.default_rng(1)
    llp = {f"S{k:03d}": p + rng.normal(scale=0.1, size=3) for k, p in enumerate(g)}
    R = so3_exp([0.3, -0.2, 1.0])
    photo = {f"P{k}": R @ p + [100.0, 200.0, 300.0] for k, p in enumerate(g)}
    res = match_auto(llp, photo)
    assert any("symmetric" in w for w in res.warnings)


def test_fixed_and_excluded_pairs_are_kept_when_matching_again(tmp_path):
    rng = np.random.default_rng(8)
    llp = _layout(rng)
    photo, truth = _photo_of(rng, llp)
    stickers = _llp_dict(llp, rng)
    res = match_auto(stickers, photo)
    first, second = res.pairs[0], res.pairs[1]
    path = save_matches(tmp_path, res)
    assert path.name == "photogrammetry_matches.json"
    doc = read_project_json(path)
    wrong = next(m for m in stickers if m not in {first.marker, second.marker} and m in {q.marker for q in res.pairs})
    for d in doc["pairs"]:  # by hand: one excluded, one fixed to a sticker it is not
        if d["photo"] == first.photo:
            d["excluded"] = True
        elif d["photo"] == second.photo:
            d["marker"], d["fixed"] = wrong, True
        elif d["marker"] == wrong:
            d["marker"] = second.marker  # (keep the file one-to-one)
    path.write_text(json.dumps(doc))
    edited = load_matches(tmp_path)
    assert next(p for p in edited.pairs if p.photo == first.photo).excluded
    again = match_auto(stickers, photo, previous=edited)
    by = {p.photo: p for p in again.pairs}
    assert by[first.photo].excluded and not by[first.photo].fixed
    assert (by[second.photo].marker, by[second.photo].fixed) == (wrong, True)  # kept as given
    assert [p for p in again.used_pairs() if p.photo == first.photo] == []
    assert sum(p.marker == wrong for p in again.used_pairs()) == 1


def test_near_limit_pairs_and_points_are_warned():
    rng = np.random.default_rng(9)
    llp = _layout(rng, n=60)
    photo, truth = _photo_of(rng, llp, keep=1.0, extra=0.0, noise=0.05)
    stickers = _llp_dict(llp, rng, noise=0.05)
    victim = next(iter(truth))
    S = match_auto(stickers, photo).similarity
    photo[victim] = S.inverse().apply(S.apply(photo[victim]) + [1.7, 0.0, 0.0])  # 1.7 mm off (limit 2)
    res = match_auto(stickers, photo)
    assert any(victim in w and "limit" in w for w in res.warnings)


def test_llp_points_are_the_stickers_in_the_common_frame_one_per_name():
    from cloudet.data.markers import MarkerSet, Observation
    from cloudet.core.se3 import make_transform

    T = {"a": np.eye(4), "b": make_transform(so3_exp([0.0, 0.0, 0.1]), [10.0, 0.0, 0.0])}
    xb = np.linalg.inv(T["b"]) @ np.array([1.0, 2.0, 3.0, 1.0])
    ms = MarkerSet([
        Observation("a", "S1", (1.0, 2.0, 3.2), kind="sticker"),
        Observation("b", "S1", tuple(xb[:3]), kind="sticker"),
        Observation("a", "S2", (5.0, 5.0, 5.0), kind="sticker", use=False),
        Observation("a", "T1", (9.0, 9.0, 9.0)),  # cones are not photogrammetry targets
        Observation("c", "S3", (0.0, 0.0, 0.0), kind="sticker"),  # no transform: left out
    ])
    pts = llp_sticker_points(ms, T)
    assert set(pts) == {"S1"}
    np.testing.assert_allclose(pts["S1"], [1.0, 2.0, 3.1], atol=1e-9)


# ---------------------------------------------------------------- the joint adjustment

from cloudet.data.scans import Scan, ScanSet
from cloudet.register.adjust import adjust  # noqa: E402
from cloudet.register.adjust import PhotoObservations  # noqa: E402
from cloudet.data.markers import MarkerSet, Observation  # noqa: E402
from cloudet.core.se3 import apply, make_transform  # noqa: E402

TRUE_POSES = {
    "a": np.eye(4),
    "b": make_transform(so3_exp([3e-4, -2e-4, 4e-4]), [0.3, -0.2, 0.4]),
    "c": make_transform(so3_exp([-2e-4, 4e-4, 1e-4]), [-0.5, 0.2, 0.3]),
}
TRUE_PHOTO = Similarity(so3_exp([0.4, -1.1, 2.0]), np.array([3000.0, -800.0, 1200.0]), 1.0002)


def _network(seed=0, photo_sigma=0.1):
    """Three scans tied only by four cones each sees (σ 0.5 mm), and ten
    stickers per scan that no other scan sees (σn 0.1, σt 0.2); the
    photogrammetry of all the stickers (σ ``photo_sigma``)."""
    rng = np.random.default_rng(seed)
    obs = []
    cones = rng.uniform(0, 2000, (4, 3))
    for sid, T in TRUE_POSES.items():
        Ti = np.linalg.inv(T)
        for k, m in enumerate(cones):
            obs.append(Observation(sid, f"T{k}", tuple(apply(Ti, (m + rng.normal(scale=0.5, size=3))[None])[0]),
                                   sigma_mm=0.5))
    stickers = {}
    base = {"a": 0.0, "b": 700.0, "c": 1400.0}
    for sid, T in TRUE_POSES.items():
        Ti = np.linalg.inv(T)
        for k in range(10):
            m = np.array([base[sid] + rng.uniform(0, 600), rng.uniform(0, 2000), rng.uniform(0, 1500)])
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            name = f"S{sid}{k}"
            stickers[name] = m
            e = n * 0.1 * rng.normal() + 0.2 * (lambda v: v - n * (v @ n))(rng.normal(size=3))
            x = apply(Ti, (m + e)[None])[0]
            ns = Ti[:3, :3] @ n
            obs.append(Observation(sid, name, tuple(x), kind="sticker", normal=tuple(ns), offset_mm=0.3,
                                   face_xyz=tuple(x - 0.3 * ns), sigma_n_mm=0.1, sigma_t_mm=0.2))
    inv = TRUE_PHOTO.inverse()
    names = sorted(stickers)
    xyz = np.array([inv.apply(stickers[m]) + rng.normal(scale=photo_sigma, size=3) for m in names])
    scans = ScanSet([Scan(s, f"{s}.ply", fixed=(s == "a")) for s in TRUE_POSES])
    return scans, MarkerSet(obs), names, xyz


def _photo(names, xyz, *, sigma=0.1, fixed_scale=False, initial=None):
    rng = np.random.default_rng(1)
    if initial is None:  # roughly known, from the matching
        initial = Similarity(so3_exp(rng.normal(size=3) * 1e-3) @ TRUE_PHOTO.rotation,
                             TRUE_PHOTO.translation + rng.normal(size=3), 1.0 if fixed_scale else 1.0)
    return PhotoObservations(
        names=tuple(f"P{m}" for m in names), markers=tuple(names), xyz=xyz,
        covariance=np.kron(np.eye(len(names)), sigma**2 * np.eye(3)), initial=initial, fixed_scale=fixed_scale,
    )


def test_photogrammetry_ties_scans_whose_stickers_no_other_scan_sees():
    scans, markers, names, xyz = _network()
    without = adjust(scans, markers)
    with_p = adjust(scans, markers, photogrammetry=_photo(names, xyz))
    for s in ("b", "c"):
        assert with_p.scans[s].translation_std_max_mm < 0.5 * without.scans[s].translation_std_max_mm, s
        probe = np.array([[300.0, 1000.0, 700.0], [1700.0, 200.0, 100.0]])
        err = np.linalg.norm(apply(with_p.transforms[s], probe) - apply(TRUE_POSES[s], probe), axis=1)
        sd = [np.sqrt(np.linalg.eigvalsh(with_p.point_covariance(s, x))[-1]) for x in probe]
        assert np.all(err < 3.5 * np.asarray(sd)), (s, err, sd)
    ph = with_p.photogrammetry
    assert abs(ph.similarity.scale - TRUE_PHOTO.scale) < 3.5 * TRUE_PHOTO.scale * ph.scale_std
    from cloudet.core.se3 import so3_log

    angle = np.linalg.norm(so3_log(ph.similarity.rotation @ TRUE_PHOTO.rotation.T))
    assert angle < 3.5 * ph.rotation_std_rad
    c = ph.centroid  # translation: at the photogrammetry centroid
    assert np.linalg.norm(ph.similarity.apply(c) - TRUE_PHOTO.apply(c)) < 3.5 * ph.translation_std_mm
    assert ph.scale_std is not None and 0 < ph.scale_std < 1e-4
    assert 0 < ph.rotation_std_rad < 1e-3 and 0 < ph.translation_std_mm < 0.2
    assert "photogrammetry" in with_p.classes and with_p.classes["photogrammetry"].count == 30
    r = ph.residuals[0]
    assert r.residual_normal_mm is not None and r.residual_tangent_mm >= 0
    assert abs(r.residual_normal_mm) <= np.linalg.norm(r.residual_mm) + 1e-12


def test_the_photogrammetry_scale_can_be_held():
    scans, markers, names, xyz = _network()
    xyz = xyz * TRUE_PHOTO.scale  # same units as the scans: scale 1
    res = adjust(scans, markers, photogrammetry=_photo(names, xyz, fixed_scale=True))
    ph = res.photogrammetry
    assert ph.similarity.scale == 1.0 and ph.scale_std is None
    assert ph.covariance.shape == (6, 6)
    np.testing.assert_allclose(ph.similarity.rotation, TRUE_PHOTO.rotation, atol=1e-4)


def test_the_photogrammetry_variance_class_is_estimated_or_held():
    scans, markers, names, xyz = _network(photo_sigma=0.3)
    est = adjust(scans, markers, photogrammetry=_photo(names, xyz, sigma=0.1), variance_components=True,
                 fixed_variance=("markers:sticker",))  # the stickers' noise as given: the classes separate
    c = est.classes["photogrammetry"]
    assert 0.2 < 0.1 / np.sqrt(c.weight_scale) < 0.4  # stated 0.1, really 0.3
    held = adjust(scans, markers, photogrammetry=_photo(names, xyz, sigma=0.1), variance_components=True,
                  fixed_variance=("markers:sticker", "photogrammetry"))
    assert held.classes["photogrammetry"].weight_scale == 1.0


def test_photogrammetry_alone_ties_a_scan_to_the_others():
    """Scan c without cones: only the photogrammetry of its stickers ties it."""
    scans, markers, names, xyz = _network()
    markers = MarkerSet([o for o in markers.observations if not (o.scan == "c" and o.kind == "cone")])
    with pytest.raises(ValueError, match="not linked"):
        adjust(scans, markers)
    res = adjust(scans, markers, photogrammetry=_photo(names, xyz))
    assert res.scans["c"].hops == 1 and res.scans["c"].translation_std_max_mm < 0.5


def test_the_scale_uncertainty_matches_its_scatter():
    """The reported 1σ of the scale against the scatter of its estimate over
    repeated surveys (all noise drawn again: the scans' and the
    photogrammetry's), so the covariance is checked, not only the solution."""
    scales, stds = [], []
    for seed in range(40):
        scans, markers, names, xyz = _network(seed=100 + seed)
        ph = adjust(scans, markers, photogrammetry=_photo(names, xyz)).photogrammetry
        scales.append(np.log(ph.similarity.scale))
        stds.append(ph.scale_std)
    assert 0.7 < np.std(scales) / np.mean(stds) < 1.4


def test_photogrammetry_points_of_unknown_stickers_are_left_out():
    scans, markers, names, xyz = _network()
    photo = _photo(names, xyz)
    photo = PhotoObservations(names=photo.names + ("PX",), markers=photo.markers + ("NOPE",),
                              xyz=np.vstack([photo.xyz, [0.0, 0.0, 0.0]]),
                              covariance=np.kron(np.eye(len(names) + 1), 0.01 * np.eye(3)), initial=photo.initial)
    res = adjust(scans, markers, photogrammetry=photo)
    assert res.photogrammetry.unused == ["PX"] and len(res.photogrammetry.residuals) == len(names)


# ---------------------------------------------------------------- in a project

from dataclasses import replace  # noqa: E402

from cloudet.data.store import RegistrationParams  # noqa: E402
from cloudet.data.markers import save_markers  # noqa: E402
from cloudet.register.photo_matching import match_project  # noqa: E402
from cloudet.data.registration_files import load_registration# noqa: E402
from cloudet.register.run import adjust_project# noqa: E402
from cloudet.data.scans import save_scans  # noqa: E402
from support import read_project_json

PARAMS = RegistrationParams(use_edges=False, variance_components=False)


def _project(tmp_path):
    scans, markers, names, xyz = _network()
    save_scans(tmp_path, scans)
    save_markers(tmp_path, markers)
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(f"P{k:02d}", tuple(p)) for k, p in enumerate(xyz)], sigma_mm=0.1))
    truth = {f"P{k:02d}": m for k, m in enumerate(names)}
    return tmp_path, truth


def test_a_project_matches_its_photogrammetry_and_adjusts_with_it(tmp_path):
    root, truth = _project(tmp_path)
    with pytest.raises(ValueError, match="Adjust"):
        match_project(root, PARAMS)  # the stickers need a registration first
    first = adjust_project(root, PARAMS)
    assert first.adjustment.photogrammetry is None
    res = match_project(root, PARAMS)
    assert {p.photo: p.marker for p in res.pairs} == truth
    assert load_matches(root).pairs == res.pairs
    second = adjust_project(root, PARAMS)
    assert second.adjustment.photogrammetry is not None
    for s in ("b", "c"):
        assert second.adjustment.scans[s].translation_std_max_mm < first.adjustment.scans[s].translation_std_max_mm
    doc = load_registration(root)
    ph = doc["photogrammetry"]
    assert len(ph["points"]) == 30 and {"residual_normal_mm", "residual_tangent_mm", "normalized"} <= set(ph["points"][0])
    assert ph["similarity"]["scale"] == pytest.approx(TRUE_PHOTO.scale, abs=3e-4)
    assert {"rotation_urad", "translation_mm", "scale_ppm"} <= set(ph["std"])
    assert "photogrammetry" in doc["classes"]


def test_photogrammetry_settings_reach_the_adjustment(tmp_path):
    root, _ = _project(tmp_path)
    adjust_project(root, PARAMS)
    match_project(root, PARAMS)
    off = adjust_project(root, replace(PARAMS, use_photogrammetry=False), save=False)
    assert off.adjustment.photogrammetry is None
    held = adjust_project(root, replace(PARAMS, photogrammetry_fixed_scale=True), save=False)
    assert held.adjustment.photogrammetry.similarity.scale == 1.0
    vc = replace(PARAMS, variance_components=True, hold_photogrammetry=True)
    assert adjust_project(root, vc, save=False).adjustment.classes["photogrammetry"].weight_scale == 1.0
    loose = replace(PARAMS, photogrammetry_sigma_mm=0.5)  # used where the file gives none
    save_photogrammetry(root, replace(load_photogrammetry(root), sigma_mm=None))
    ph = adjust_project(root, loose, save=False).adjustment.photogrammetry
    # as the residual: in the common frame (s R C Rᵀ s; isotropic here, so only the scale shows)
    np.testing.assert_allclose(ph.residuals[0].covariance, 0.25 * ph.similarity.scale ** 2 * np.eye(3), atol=1e-15)


def test_an_adjustment_that_reaches_the_iteration_limit_is_saved_separately(tmp_path, monkeypatch):
    from cloudet.data.registration_files import transforms_path
    from cloudet.register.adjustment_inputs import AdjustmentInputs
    from cloudet.register.solution_store import use_in_measure

    root, _ = _project(tmp_path)
    adjust_project(root, PARAMS)
    in_use = transforms_path(root).read_bytes()
    normal_adjust = AdjustmentInputs.adjust

    def with_iteration_limit(inputs, params):
        return normal_adjust(inputs, params, max_iterations=1, tol=0)

    monkeypatch.setattr(AdjustmentInputs, "adjust", with_iteration_limit)
    result = adjust_project(root, PARAMS)
    assert result.saved_solution_id is not None
    with pytest.raises(ValueError, match="did not converge"):
        use_in_measure(root, result.saved_solution_id)
    assert transforms_path(root).read_bytes() == in_use


def test_three_pairs_by_hand_in_a_project(tmp_path):
    root, truth = _project(tmp_path)
    adjust_project(root, PARAMS)
    hand = [(m, p) for p, m in list(truth.items())[:3]]
    res = match_project(root, PARAMS, pairs=hand)
    assert {p.photo: p.marker for p in res.pairs} == truth


def test_matches_that_no_longer_fit_the_points_stop_the_adjustment(tmp_path):
    """Pairs refer to points by name and position: re-imported points that
    were renumbered (or a point removed) make Adjust refuse, saying which,
    instead of adjusting with pairs that mean other points."""
    root, truth = _project(tmp_path)
    adjust_project(root, PARAMS)
    match_project(root, PARAMS)
    adjust_project(root, PARAMS)
    before = (root / "registration" / "transforms.json").read_text()
    pts = load_photogrammetry(root).points
    names = [p.name for p in pts]
    renumbered = [replace(p, name=names[(k + 1) % len(names)]) for k, p in enumerate(pts)][1:]
    save_photogrammetry(root, PhotoSet(renumbered, sigma_mm=0.1))
    with pytest.raises(ValueError, match="Match again") as e:
        adjust_project(root, PARAMS)
    assert names[0] in str(e.value)  # its point is gone
    assert (root / "registration" / "transforms.json").read_text() == before
    res = match_project(root, PARAMS)    # matching again fits the new points
    assert len(res.used_pairs()) == 29
    adjust_project(root, PARAMS)


def test_a_fixed_pair_whose_sticker_is_gone_is_kept_and_stops_the_adjustment(tmp_path):
    root, truth = _project(tmp_path)
    adjust_project(root, PARAMS)
    photo, marker = next(iter(truth.items()))
    match_project(root, PARAMS, pairs=[(m, p) for p, m in list(truth.items())[:3]])
    ms = load_markers_(root)
    save_markers(root, MarkerSet([replace(o, marker="RENAMED") if o.marker == marker else o
                                  for o in ms.observations], sigma_mm=ms.sigma_mm))
    res = match_project(root, PARAMS)
    kept = next(p for p in res.pairs if p.photo == photo)
    assert (kept.marker, kept.fixed) == (marker, True)       # not dropped
    assert any(photo in w and "not found" in w for w in res.warnings)
    with pytest.raises(ValueError, match=photo):
        adjust_project(root, PARAMS)


def test_photogrammetry_with_no_point_on_an_observed_sticker_is_said(tmp_path):
    root, truth = _project(tmp_path)
    adjust_project(root, PARAMS)
    match_project(root, PARAMS)
    ms = load_markers_(root)
    save_markers(root, MarkerSet([o for o in ms.observations if o.kind != "sticker"]
                                 + [replace(o, use=False) for o in ms.observations if o.kind == "sticker"],
                                 sigma_mm=ms.sigma_mm))
    with pytest.raises(ValueError, match="Match again"):
        adjust_project(root, PARAMS)  # every pair's sticker is no longer used


def load_markers_(root):
    from cloudet.data.markers import load_markers

    return load_markers(root)



def test_cli_imports_matches_and_adjusts_with_photogrammetry(tmp_path, capsys):
    """cloudet photogrammetry <project> import <csv> [--units] / match [--pair STICKER=POINT …],
    then cloudet register --adjust-only uses it."""
    from cloudet.cli import main

    root, truth = _project(tmp_path / "p")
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

    root, _truth = _project(tmp_path / "p")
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


@pytest.mark.parametrize("datum", [False, True])
def test_the_poses_covariance_with_the_photogrammetry_points_is_their_sensitivity_times_the_points_noise(datum):
    """D71: Cov(pose, photogrammetry point) from the solution equals (dx/dy) · C, here checked against the
    adjustment solved again with one coordinate moved (finite differences), in the frame of the result
    (the photogrammetry frame, or a fixed scan's)."""
    from cloudet.core.se3 import skew

    scans, markers, names, xyz = _network()
    sigma = 0.1
    xyz = xyz * TRUE_PHOTO.scale
    photo = _photo(names, xyz, sigma=sigma, fixed_scale=True)
    if datum:
        photo = replace(photo, initial=Similarity(TRUE_PHOTO.rotation, TRUE_PHOTO.translation, 1.0))
    base = adjust(scans, markers, photogrammetry=photo, photogrammetry_datum=datum)
    assert base.photo_cross.shape == (base.covariance.shape[0], 3 * len(names)) and len(base.photo_names) == len(names)
    np.testing.assert_allclose(base.photo_covariance, photo.covariance)
    probe = np.array([300.0, 1000.0, 700.0])
    eps = 1e-3
    for s in ("b", "c"):
        k = base.scan_columns[s]
        y = apply(base.transforms[s], probe[None])[0]
        J = np.hstack([-skew(y - base.origin), np.eye(3)])
        for i, coord in ((0, 0), (7, 2), (15, 1)):
            moved = xyz.copy()
            moved[i, coord] += eps
            res = adjust(scans, markers, photogrammetry=replace(photo, xyz=moved), photogrammetry_datum=datum)
            dp = (apply(res.transforms[s], probe[None])[0] - y) / eps
            predicted = J @ base.photo_cross[k:k + 6, 3 * i + coord] / sigma ** 2
            np.testing.assert_allclose(dp, predicted, atol=2e-4 + 2e-3 * np.abs(predicted).max())


def test_observations_omit_only_points_assigned_to_the_excluded_objects(tmp_path):
    from cloudet.data.store import RegistrationParams
    from cloudet.data.markers import MarkerSet, Observation
    from cloudet.data.photogrammetry import (
        MatchPair,
        MatchResult,
        PhotoPoint,
        PhotoSet,
        Similarity,
        save_matches,
        save_photogrammetry,
    )
    from cloudet.register.photo_matching import photogrammetry_observations

    from cloudet.data.objects import Face, Obj, Objects, save_objects

    names = ["P1", "P2", "P3", "P4"]
    save_objects(tmp_path, Objects([Obj("rack", "Rack", faces=[Face("top", "Top", photo=("P1", "P3"))])]))
    pts = [PhotoPoint(n, (float(i), 0.0, 0.0), sigma_mm=0.1) for i, n in enumerate(names)]
    save_photogrammetry(tmp_path, PhotoSet(pts))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)),
                                       [MatchPair(n, f"S{i}", photo_xyz=p.xyz) for i, (n, p) in enumerate(zip(names, pts))],
                                       tolerance_mm=2.0))
    markers = MarkerSet([Observation("a", f"S{i}", (float(i), 0.0, 0.0), kind="sticker") for i in range(4)])
    every = photogrammetry_observations(tmp_path, RegistrationParams(), markers)
    assert list(every.names) == names
    some = photogrammetry_observations(tmp_path, RegistrationParams(photogrammetry_exclude=("rack",)), markers)
    assert list(some.names) == ["P2", "P4"] and some.covariance.shape == (6, 6)
