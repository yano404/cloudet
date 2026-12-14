"""Check reference point files, observation records and the Objects tree."""

from __future__ import annotations


import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from tests.support.object_samples import sample_objects
from cloudet.register.reference_points import (
    apply_cone_rows,
    validate_cone_rows,
    edit_note,
    import_world,
    load_reference_points,
    reference_observation_rows,
    parse_rows,
    save_reference_points,
    world_rows,
)
from cloudet.data.references import RefObservation, RefPoint, References, World, load_references
from cloudet.data.reference_tables import import_table
from cloudet.register.object_tree import objects_tree
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.scans import Scan, ScanSet
from cloudet.mark.sticker_table import export_markers, sticker_table
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity
from cloudet.data.scans import save_scans

STICKER = Observation("scan_5", "S001", (10.0, 0.0, 0.3), kind="sticker", normal=(0.0, 0.0, 1.0),
                      face_xyz=(10.0, 0.0, 0.0), offset_mm=0.3)


def _project(tmp_path, cones=()):
    root = tmp_path / "proj"
    (root / "ply").mkdir(parents=True)
    scans = []
    for k, sid in enumerate(("scan_5", "scan_6")):
        write_ply_xyz(root / "ply" / f"{sid}.ply", np.zeros((5, 3)))
        scans.append(Scan(sid, f"ply/{sid}.ply", fixed=k == 0))
    save_scans(root, ScanSet(scans))
    save_markers(root, MarkerSet(list(cones) + [STICKER], sigma_mm=0.03))
    return root


CONES = (Observation("scan_5", "T1", (1.0, 2.0, 3.0)), Observation("scan_6", "T1", (1.0, 2.0, 3.1), sigma_mm=0.02),
         Observation("scan_6", "T2", (5.0, 5.0, 5.0), note="probe"))


@pytest.fixture
def saved_cones(tmp_path):
    return load_reference_points(_project(tmp_path, CONES))


def test_cone_rows_keep_their_provenance(saved_cones):
    st = saved_cones
    assert st.default_sigma_mm == 0.03 and st.sticker_names == {"S001"} and not st.notes
    rows = {(r["scan"], r["id"]): r for r in reference_observation_rows(st.references)}
    assert sorted(rows) == [("scan_5", "T1"), ("scan_6", "T1"), ("scan_6", "T2")]
    assert rows[("scan_6", "T2")]["note"] == "probe" and rows[("scan_6", "T2")]["source"] == "markers.json"
    assert st.references.point("T1").world is None and world_rows(st.references) == []


def test_cone_table_marks_absent_sigma(saved_cones):
    """Cone rows distinguish missing sigma from a value."""
    st = saved_cones
    rows = {(r["scan"], r["id"]): r for r in reference_observation_rows(st.references)}
    assert rows[("scan_5", "T1")]["sigma"] == "" and rows[("scan_6", "T1")]["sigma"] == "0.02"
    t1 = st.references.point("T1")
    assert t1.observations[0].covariance is None and np.allclose(t1.observations[1].covariance, np.eye(3) * 4e-4)


def test_table_edit_updates_both_records(tmp_path):
    """Rows edited in the table are saved to both files with their provenance."""
    root = _project(tmp_path, CONES)
    st = load_reference_points(root)
    rows = reference_observation_rows(st.references)
    rows = [r for r in rows if r["id"] != "T2"]  # deleted
    corrected = next(r for r in rows if r["scan"] == "scan_5")
    corrected.update(z="3.25", source="typed")  # corrected (the table marks a row edited by hand "typed")
    rows.append({"scan": "scan_5", "id": "T3", "x": "7", "y": "8", "z": "9", "sigma": "0", "use": "true",
                 "class": "cone", "note": "", "source": "typed"})
    _, checks = validate_cone_rows(rows, ["scan_5", "scan_6"], sticker_names=st.sticker_names)
    assert [(c.row, c.level) for c in checks if c.level == "error"] == [(2, "error")]  # σ 0: markers.json needs > 0
    rows[2]["sigma"] = "0.05"
    parsed, checks = validate_cone_rows(rows, ["scan_5", "scan_6"], sticker_names=st.sticker_names)
    assert [c.text for c in checks if "ties nothing" in c.text] == [
        "T3: no other scan observes it and it has no world position (it ties nothing)"]
    new = apply_cone_rows(st.references, rows, parsed, at="2026-12-01T10:00:00+00:00")
    save_reference_points(root, new)
    m = load_markers(root)
    assert [(o.kind, o.scan, o.marker) for o in m.observations] == [
        ("cone", "scan_5", "T1"), ("cone", "scan_6", "T1"), ("cone", "scan_5", "T3"), ("sticker", "scan_5", "S001")]
    assert m.observations[0].xyz == (1.0, 2.0, 3.25) and m.observations[2].sigma_mm == pytest.approx(0.05)
    assert m.observations[3] == STICKER and m.sigma_mm == 0.03  # the stickers and the file's σ as they were
    again = load_reference_points(root)
    assert not again.notes
    e = {(x["op"], x["target"]): x for x in again.references.edits}
    assert e[("remove observation", "T2@scan_6")]["before"]["note"] == "probe"
    assert e[("set observation", "T1@scan_5")]["before"]["xyz"] == [1.0, 2.0, 3.0]
    assert e[("set observation", "T3@scan_5")]["before"] is None
    assert edit_note(again.references, "scan_5", "T1") == "12-01 · was 1.000, 2.000, 3.000"
    src = {(r["scan"], r["id"]): r["source"] for r in reference_observation_rows(again.references)}
    assert src == {("scan_5", "T1"): "typed", ("scan_6", "T1"): "markers.json", ("scan_5", "T3"): "typed"}


@pytest.fixture
def reference_and_marker_exports(tmp_path):
    a = _project(tmp_path / "a")
    b = _project(tmp_path / "b")
    st = load_reference_points(a)
    rows = [{"scan": o.scan, "id": o.marker, "x": str(o.xyz[0]), "y": str(o.xyz[1]), "z": str(o.xyz[2]),
             "sigma": "" if o.sigma_mm is None else str(o.sigma_mm), "use": "true", "class": "cone", "note": o.note,
             "source": "typed"} for o in CONES]
    parsed, _ = validate_cone_rows(rows, ["scan_5", "scan_6"])
    save_reference_points(a, apply_cone_rows(st.references, rows, parsed))
    export_markers(b, sticker_table(b, [], manual=list(CONES))[1])  # Mark: Enter markers… then Export
    return a, b


def test_mark_export_matches_table(reference_and_marker_exports):
    """Mark export matches the reference table export."""
    reference, marker = reference_and_marker_exports
    assert load_markers(reference).observations == load_markers(marker).observations


def test_later_export_wins_over_table_xyz(reference_and_marker_exports):
    """Later export overrides the reference table coordinates."""
    a, _ = reference_and_marker_exports
    moved = [Observation("scan_5", "T1", (1.0, 2.0, 3.5))] + list(CONES[1:])
    export_markers(a, sticker_table(a, [], manual=moved)[1])
    st = load_reference_points(a)
    assert st.references.point("T1").observations[0].xyz == (1.0, 2.0, 3.5)
    assert st.references.point("T1").observations[0].source == "markers.json"
    assert st.notes == ["T1 in scan_5: changed in markers.json after references.json was saved "
                        "taken from markers.json"]


def test_every_row_is_checked_before_saving(tmp_path):
    text = ("scan,marker,x,y,z,use,class,note\n"
            "scan_5,T1,1,2,3,true,cone,a\n"
            "scan_5,T1,1,2,3,true,cone,twice\n"
            "scan_9,T2,1,2,3,true,cone,unknown scan\n"
            "scan_6,T3,1,x,3,true,cone,not a number\n"
            "scan_6,T1,1,2,3.1,true,cone,\n")
    rows, per_scan = parse_rows(text, source="file")
    assert per_scan and [r["source"] for r in rows] == ["file:2", "file:3", "file:4", "file:5", "file:6"]
    _, checks = validate_cone_rows(rows, ["scan_5", "scan_6"])
    errors = {c.row: c.text for c in checks if c.level == "error"}
    assert sorted(errors) == [1, 2, 3]
    assert "twice" in errors[1] and "unknown scan" in errors[2] and "not a number" in errors[3]
    assert {c.row for c in checks if "no σ" in c.text} == {0, 4}
    # pasted from a spreadsheet: tabs, no header (the table's column order)
    pasted, _ = parse_rows("scan_5\tT9\t1\t2\t3\t0.02\n")
    assert pasted[0]["id"] == "T9" and pasted[0]["sigma"] == "0.02" and pasted[0]["source"] == "pasted"
    _, checks = validate_cone_rows(pasted + [dict(pasted[0], scan="scan_6", sigma="", **{"class": "sticker"})], ["scan_5", "scan_6"])
    assert any(c.level == "error" and "class 'sticker'" in c.text for c in checks)
    # an ID one scan observes ties nothing, unless another scan's observation kept beside the rows (an import's
    # other rows), a sticker of that name or a world position ties it
    _, alone = validate_cone_rows(pasted, ["scan_5", "scan_6"])
    assert [c.text for c in alone if "ties nothing" in c.text] == [
        "T9: no other scan observes it and it has no world position (it ties nothing)"]
    other = References([RefPoint("T9", None, [RefObservation("scan_6", (1, 2, 3))])])
    for kw in ({"also": other}, {"sticker_names": {"T9"}},
               {"world": References([RefPoint("T9", World((0, 0, 0)))])}):
        assert not [c for c in validate_cone_rows(pasted, ["scan_5", "scan_6"], **kw)[1] if "ties nothing" in c.text], kw


def test_cones_import_csv_reads_as_it_is(tmp_path):
    csv_text = ("scan,marker,x,y,z,use,class,note\n"
                "scan_5,T1,-827.6270,133.5620,409.7990,true,cone,scan_1 (PolyWorks 位置 1) → scan_1a\n"
                "scan_6,T1,-827.6000,133.5000,409.8000,true,cone,\n")
    rows, per_scan = parse_rows(csv_text, source="file")
    parsed, checks = validate_cone_rows(rows, ["scan_5", "scan_6"])
    assert per_scan and not [c for c in checks if c.level == "error"]
    assert [o.xyz for o in parsed.point("T1").observations] == [(-827.627, 133.562, 409.799), (-827.6, 133.5, 409.8)]
    assert parsed.point("T1").observations[0].note.startswith("scan_1 (PolyWorks")


@pytest.fixture
def imported_world_points(tmp_path):
    root = _project(tmp_path, CONES)
    st = load_reference_points(root)
    w, checks = import_table("ID,X,Y,Z,sigma\nT1,10,20,30,0.2\nZBL1D11,1,2,3,\n")
    new = import_world(st.references, w, at="2026-12-01T10:00:00+00:00")
    save_reference_points(root, new)
    return root, new


def test_world_points_do_not_affect_adjust(imported_world_points):
    """Imported world points are not used in adjustment."""
    root, new = imported_world_points
    rows = world_rows(new)
    assert [(r["id"], r["use"], r["sx"]) for r in rows] == [("T1", "none", "0.2"), ("ZBL1D11", "none", "")]
    again = load_reference_points(root)
    assert again.references.point("T1").world.use == "none"
    assert again.references.point("ZBL1D11").world.covariance is None  # not given (≠ 0)
    assert [e["op"] for e in again.references.edits] == ["set world", "set world"]


def test_save_preserves_anisotropic_cones(imported_world_points):
    """Saving anisotropic cone covariance preserves the records."""
    root, _ = imported_world_points
    before = (root / "registration" / "markers.json").read_bytes()
    bad = load_reference_points(root).references
    bad.point("T2").observations[0] = RefObservation("scan_6", (5.0, 5.0, 5.0), np.diag([0.01, 0.02, 0.03]))
    with pytest.raises(ValueError, match="cannot be written to markers.json"):
        save_reference_points(root, bad)
    assert (root / "registration" / "markers.json").read_bytes() == before
    assert load_references(root).point("T2").observations[0].covariance is None


# ---------------------------------------------------------------------- the Objects tab


@pytest.fixture
def listed_reference_matches():
    pts = {"ZBOXL11": (0, -100, 400), "ZBOXL12": (0, 100, 400), "ZBOXL13": (0, 100, 600), "ZBOXL14": (0, -100, 600),
           "ZBL1D11": (200, -50, 1000), "ZBL1D12": (400, -50, 1000), "ZBL1D13": (400, 50, 1000),
           "ZBL1D14": (200, 50, 1000), "ZBL1D21": (260, 0, 1024), "ZBL1D22": (340, 0, 1024)}
    pts = {k: np.asarray(v, float) for k, v in pts.items()}
    objs = sample_objects(pts)
    objs.objects = objs.objects[:2]
    I = Similarity(np.eye(3), np.zeros(3))
    pairs = [MatchPair("ZBOXL11", "S1", tuple(pts["ZBOXL11"]), 0.3), MatchPair("ZBOXL12", "S2", tuple(pts["ZBOXL12"]), 1.6),
             MatchPair("ZBL1D11", "S3", tuple(pts["ZBL1D11"]), 0.5, excluded=True)]
    matches = MatchResult(I, pairs, 2.0, unmatched_photo=["ZBOXL13", "ZBOXL14"])
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet
    from cloudet.register.match_layout import match_layout

    positions = {"S1": pts["ZBOXL11"] + (0.3, 0., 0.), "S2": pts["ZBOXL12"] + (1.6, 0., 0.)}
    markers = MarkerSet([Observation(scan, name, tuple(positions[name]), kind="sticker", normal=(1., 0., 0.),
                                    face_xyz=tuple(pts[point]), offset_mm=positions[name][0] - pts[point][0])
                         for scan, name, point in (("scan_5", "S1", "ZBOXL11"), ("scan_6", "S1", "ZBOXL11"),
                                                   ("scan_5", "S2", "ZBOXL12"))])
    photo = PhotoSet([PhotoPoint(name, tuple(point)) for name, point in pts.items()])
    pairing = match_layout(photo, markers, matches, {"scan_5": np.eye(4), "scan_6": np.eye(4)}, None)
    return objects_tree(objs, pts, matches=matches, markers=markers, pairing=pairing)


def test_paired_stickers_list_observers(listed_reference_matches):
    """Paired stickers list the scans that observe them."""
    top, _ = listed_reference_matches
    assert [n.label for n in top] == ["Block", "Box"]
    box_face = top[1].children[0]
    labels = {c.label: c for c in box_face.children}
    assert labels["ZBOXL11 ↔ S1"].info == "scan_5, scan_6" and [c.label for c in labels["ZBOXL11 ↔ S1"].children] == [
        "scan_5", "scan_6"]


def test_nearby_pair_shows_distance(listed_reference_matches):
    """Points near the match limit show their distance."""
    top, _ = listed_reference_matches
    labels = {child.label: child for child in top[1].children[0].children}
    assert labels["ZBOXL12 ↔ S2"].flag == "near limit" and labels["ZBOXL12 ↔ S2"].info.startswith("⚠ 1.60 mm")


def test_unpaired_point_names_nearest(listed_reference_matches):
    """Unpaired point shows the nearest sticker."""
    top, _ = listed_reference_matches
    labels = {child.label: child for child in top[1].children[0].children}
    assert labels["ZBOXL13 — no marked sticker"].info == "nearest 200 mm (S2)"  # the registration's sticker S2


def test_object_tree_lists_proposed_levels(listed_reference_matches):
    """Object tree lists the proposed levels."""
    top, _ = listed_reference_matches
    block_face = top[0].children[0]
    assert block_face.flag == "proposed"
    assert block_face.info == "2 levels proposed (24.0 mm, tilt unavailable)"


def test_object_tree_flags_excluded_point(listed_reference_matches):
    """Object tree marks the excluded point."""
    top, _ = listed_reference_matches
    assert "ZBL1D11 — excluded" in [child.label for child in top[0].children[0].children]


def test_summary_counts_by_match_state(listed_reference_matches):
    """Reference summary counts points by match state."""
    _, summary = listed_reference_matches
    assert (summary.points, summary.matched, summary.unmatched, summary.near_limit, summary.excluded,
            summary.proposed) == (10, 2, 7, 1, 1, 1)


def test_import_keeps_disabled_scan_cones(tmp_path):
    """Review: the observations of a disabled scan are known (scans.json), kept by an import, and an import adds
    or replaces, never removes; a row that did not pass the checks is refused, never read as deleted.

    An import never removes the observations of a scan left out of registration.
    """
    from cloudet.data.scans import known_scan_ids
    from cloudet.data.scans import load_scans

    root = _project(tmp_path, CONES)
    scans = load_scans(root)
    save_scans(root, ScanSet([s if s.id != "scan_6" else Scan(s.id, s.cloud, enabled=False) for s in scans.scans]))
    known = known_scan_ids(load_scans(root))
    assert known == ["scan_5", "scan_6"]
    st = load_reference_points(root)
    rows, _ = parse_rows("scan,id,x,y,z\nscan_5,T1,1,2,3.5\n", source="c.csv")
    parsed, checks = validate_cone_rows(rows, known, world=st.references, sticker_names=st.sticker_names)
    assert not [c for c in checks if c.level == "error"]
    new = apply_cone_rows(st.references, rows, parsed, remove_missing=False)
    save_reference_points(root, new)
    assert sorted((o.scan, o.marker) for o in load_markers(root).observations if o.kind != "sticker") == [
        ("scan_5", "T1"), ("scan_6", "T1"), ("scan_6", "T2")]
    # every row of the table checked against the known scans: the disabled scan's rows pass
    all_rows = reference_observation_rows(load_reference_points(root).references)
    _, checks = validate_cone_rows(all_rows, known)
    assert not [c for c in checks if c.level == "error"]
    # a row with an error (here an unknown scan) is refused, not taken as the old row deleted
    bad = [dict(r, scan="scan_9") if r["id"] == "T2" else r for r in all_rows]
    parsed, _ = validate_cone_rows(bad, known)
    with pytest.raises(ValueError, match="did not pass"):
        apply_cone_rows(load_reference_points(root).references, bad, parsed)


@pytest.fixture
def reimported_references(tmp_path):
    root = _project(tmp_path, CONES)
    for z in ("3.5", "3.6"):
        st = load_reference_points(root)
        rows, _ = parse_rows(f"scan,id,x,y,z,sigma\nscan_5,T1,1,2,{z},0.04\n", source="c.csv")
        parsed, _ = validate_cone_rows(rows, ["scan_5", "scan_6"])
        save_reference_points(root, apply_cone_rows(st.references, rows, parsed, remove_missing=False))
    return root


def test_reimporting_keeps_the_row_source(reimported_references):
    root = reimported_references
    src = {(r["scan"], r["id"]): r["source"] for r in reference_observation_rows(load_reference_points(root).references)}
    assert src[("scan_5", "T1")] == "c.csv:2"


def test_newer_marker_sigma_wins(reimported_references):
    """A later marker sigma overrides the reference table."""
    root = reimported_references
    m = load_markers(root)  # Mark changes T1's σ only
    save_markers(root, MarkerSet([o if (o.scan, o.marker) != ("scan_5", "T1") else Observation(
        o.scan, o.marker, o.xyz, sigma_mm=0.07) for o in m.observations], sigma_mm=m.sigma_mm))
    st = load_reference_points(root)
    o = next(o for o in st.references.point("T1").observations if o.scan == "scan_5")
    assert np.allclose(o.covariance, np.eye(3) * 0.07 ** 2) and o.source == "markers.json" and st.notes


@pytest.mark.parametrize("published_markers", [False, True])
def test_reopen_rolls_back_interrupted_save(tmp_path, published_markers):
    """Reopening restores the references before an interrupted save."""
    import subprocess
    import sys

    from cloudet.data.markers import markers_path
    from cloudet.data.project_updates import recover_project_update
    from cloudet.data.references import references_path

    root = _project(tmp_path, CONES)
    references = load_reference_points(root).references
    references.set_world("T1", (1., 2., 3.))
    save_reference_points(root, references)
    paths = (markers_path(root), references_path(root))
    before = tuple(path.read_bytes() for path in paths)
    writer = """
from pathlib import Path
import os
import sys
from cloudet.data import markers
from cloudet.register.reference_points import load_reference_points, save_reference_points

root = Path(sys.argv[1])
state = load_reference_points(root)
state.references.set_observation("T1", "scan_5", (1., 2., 3.25))
save = markers.save_markers

def stop(*arguments, **options):
    if sys.argv[2] == "True":
        save(*arguments, **options)
    os._exit(23)

markers.save_markers = stop
save_reference_points(root, state.references, based_on=state.based_on)
"""
    process = subprocess.run([sys.executable, "-B", "-c", writer, str(root), str(published_markers)], check=False)
    assert process.returncode == 23

    recover_project_update(root)

    assert tuple(path.read_bytes() for path in paths) == before


def _interrupted_references(root, *, keep_before):
    from cloudet.data.formats import REFERENCES, store_payload
    from cloudet.data.markers import manual_digest
    from cloudet.data.references import references_path, reference_points_payload

    current = load_reference_points(root).references
    current.set_world("T1", (6., 7., 8.))
    before = manual_digest(CONES)
    target = references_path(root)
    if keep_before:
        store_payload(target.with_name("references.json.bak"), REFERENCES,
                      {**reference_points_payload(current), "sync": {"before": before, "after": before}}, root=root)
    current.set_observation("T1", "scan_5", (1., 2., 3.25))
    current.set_world("T1", (9., 9., 9.))
    after = manual_digest([Observation("scan_5", "T1", (1., 2., 3.25)), *CONES[1:]])
    return store_payload(target, REFERENCES, {**reference_points_payload(current), "sync": {"before": before, "after": after}}, root=root)


def test_interrupted_save_reads_prior_cones(tmp_path):
    """An older interrupted save reads the prior cones without writing."""
    root = _project(tmp_path, CONES)
    target = _interrupted_references(root, keep_before=False)
    original = target.read_bytes()

    restored = load_reference_points(root)

    point = restored.references.point("T1")
    assert point.observations[0].xyz == (1.0, 2.0, 3.0)
    assert point.world is None
    assert "former reference details were not recorded" in restored.notes[0]
    assert target.read_bytes() == original


def test_interrupted_save_reads_valid_backup(tmp_path):
    """An older interrupted save uses the verified reference backup."""
    root = _project(tmp_path, CONES)
    _interrupted_references(root, keep_before=True)

    restored = load_reference_points(root)

    assert restored.references.point("T1").world.xyz == (6., 7., 8.)


def test_save_keeps_interrupted_reference(tmp_path):
    """Saving keeps the interrupted reference file."""
    root = _project(tmp_path, CONES)
    target = _interrupted_references(root, keep_before=False)
    original = target.read_bytes()
    state = load_reference_points(root)

    save_reference_points(root, state.references, based_on=state.based_on)

    assert target.with_name("references.json.interrupted").read_bytes() == original


def test_stale_table_keeps_newer_world_edit(tmp_path):
    """A saved world edit cannot be replaced by an older table."""
    from cloudet.data.markers import ChangedMeanwhile

    root = _project(tmp_path, CONES)
    old = load_reference_points(root)
    pending = load_reference_points(root)
    pending.references.set_world("T1", (2., 3., 4.))
    _, saved = save_reference_points(root, pending.references, based_on=pending.based_on)
    before = saved.stat().st_mtime_ns

    with pytest.raises(ChangedMeanwhile, match="references.json changed"):
        save_reference_points(root, old.references, based_on=old.based_on)

    assert saved.stat().st_mtime_ns == before


def test_nested_save_keeps_positions(tmp_path):
    """An enclosing position update keeps its catalog change."""
    from cloudet.data.position_migration import position_record_paths
    from cloudet.data.project_updates import project_update
    from cloudet.data.scans import load_scans
    from cloudet.register.position_edits import edit_position

    root = _project(tmp_path, CONES)
    with project_update(root, position_record_paths(root)):
        position = edit_position(root, None, "Added position")
        state = load_reference_points(root)
        state.references.set_observation("T1", "scan_5", (1., 2., 4.))
        save_reference_points(root, state.references, based_on=state.based_on)

    assert any(item.id == position for item in load_scans(root).positions)
