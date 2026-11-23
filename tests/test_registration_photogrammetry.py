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


# ---------------------------------------------------------------- matching to the LLP stickers

from cloudet.registration.photogrammetry import (  # noqa: E402
    Similarity,
    llp_sticker_points,
    load_matches,
    match_auto,
    match_from_pairs,
    save_matches,
)
from cloudet.registration.se3 import so3_exp  # noqa: E402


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
    assert set(res.unmatched_photo) == set(photo) - set(got)
    assert set(res.unmatched_markers) == (set(stickers) | set(extra_llp)) - set(got.values())


def test_three_pairs_given_by_hand_match_the_rest():
    rng = np.random.default_rng(5)
    llp = _layout(rng)
    photo, truth = _photo_of(rng, llp, scale=1e-3)
    stickers = _llp_dict(llp, rng)
    hand = [(m, p) for p, m in list(truth.items())[:3]]
    res = match_from_pairs(stickers, photo, hand)
    assert {p.photo: p.marker for p in res.pairs} == {k: v for k, v in truth.items() if v in stickers}
    assert {(p.marker, p.photo) for p in res.pairs if p.state == "fixed"} == set(hand)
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
    doc = json.loads(path.read_text())
    for d in doc["pairs"]:  # by hand: one excluded, a wrong one fixed
        if d["photo"] == first.photo:
            d["state"] = "excluded"
    path.write_text(json.dumps(doc))
    edited = load_matches(tmp_path)
    assert next(p for p in edited.pairs if p.photo == first.photo).state == "excluded"
    again = match_auto(stickers, photo, previous=edited)
    by = {p.photo: p for p in again.pairs}
    assert by[first.photo].state == "excluded" and by[second.photo].state == "auto"
    assert [p for p in again.used_pairs() if p.photo == first.photo] == []
    np.testing.assert_allclose(load_matches(tmp_path).similarity.rotation, res.similarity.rotation, atol=1e-9)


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
    from cloudet.registration.markers import MarkerSet, Observation
    from cloudet.registration.se3 import make_transform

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
