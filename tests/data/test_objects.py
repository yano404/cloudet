"""Project objects, face sources, reference points and solutions."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.data.face_decisions import FaceDecisions, FaceExclusion
from cloudet.data.formats import OBJECTS, load_payload
from cloudet.data.input_versions import INPUTS, InputSnapshot
from cloudet.data.layout import scan_dir
from cloudet.data.mark_assignment import MarkPlane
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_object_listing, load_objects, object_catalogue_payload, objects_path, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import record_catalogue_command
from cloudet.data.operations.catalogue_picks import record_measured_pick
from cloudet.data.operations.catalogue_splits import record_level_split
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.osfiles import glob_files
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import UnsupportedRecord, edit_entry, previous_record_path, read_record, write_record
from cloudet.data.reference_tables import import_table
from cloudet.data.references import References, World, load_references, save_references
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.solutions import check_solution, load_solutions, record_solution, save_solution
from cloudet.measure.pick_routing import PickInfo, add_pick, route_pick
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.object_samples import named_photo_points, sample_objects
from tests.support.project_records import read_project_json, save_plane


@pytest.fixture
def manually_edited_objects(tmp_path):
    objs = sample_objects(named_photo_points())
    objs.rename_object("BOX", "BOX (measuring fixture)")
    objs.rename_face("BOX_L", "BOX left")
    other = objs.add_object("chamber")
    objs.move_face("FRAME_D", other.id)
    objs.move_face("BOX_U", None)
    objs.edits = [
        edit_entry("rename object", "BOX", "Box", "BOX (measuring fixture)", "t1"),
        edit_entry("rename face", "BOX_L", "left", "BOX left", "t2"),
        edit_entry("add object", "chamber", None, "chamber", "t3"),
        edit_entry("move face", "FRAME_D", "FRAME", "chamber", "t4"),
        edit_entry("move face", "BOX_U", "BOX", None, "t5"),
    ]
    face, added = add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(10)), {}, add_to="BOX_L"),
                           PickInfo("s1", np.arange(10)))
    assert added == 10
    save_objects(tmp_path, objs)
    return objs, load_objects(tmp_path)


def test_manual_edit_history_round_trips(tmp_path, manually_edited_objects):
    """Manual edits round trip with their history."""
    objs, back = manually_edited_objects
    assert [(e["op"], e["before"], e["after"]) for e in objs.edits] == [
        ("rename object", "Box", "BOX (measuring fixture)"), ("rename face", "left", "BOX left"),
        ("add object", None, "chamber"), ("move face", "FRAME", "chamber"), ("move face", "BOX", None)]
    assert back.edits == objs.edits and back.proposals == objs.proposals
    assert read_project_json(tmp_path / "objects" / "objects.json")["version"] == 1


def test_load_keeps_manual_owners(manually_edited_objects):
    """Loaded faces keep their manual owners."""
    _, back = manually_edited_objects
    assert back.object("chamber").faces[0].id == "FRAME_D" and back.unassigned[0].id == "BOX_U"


def test_saved_picks_keep_vertex_regions(manually_edited_objects):
    """Saved picks keep their selected regions."""
    _, back = manually_edited_objects
    np.testing.assert_array_equal(back.face("BOX_L").picks("s1")[0].region, np.arange(10))


# ---------------------------------------------------------------------- reference points


def test_absent_covariance_is_not_zero(tmp_path):
    """A covariance not in the file is not a zero one."""
    table = "scan,marker,x,y,z,use,class,note\ns1,T1,1,2,3,true,cone,\ns2,T1,4,5,6,true,cone,\n"
    refs, checks = import_table(table, scans=["s1", "s2"])
    assert all(o.covariance is None for o in refs.point("T1").observations)
    assert [c.text for c in checks] == ["T1: no σ (its covariance is not in the file)"] * 2
    refs2, checks2 = import_table("id,x,y,z,sigma\nW1,1,2,3,0\nW2,1,2,3,0.5\n")  # no scan column: world positions
    w1, w2 = refs2.point("W1").world, refs2.point("W2").world
    assert w1.use == "none" and np.array_equal(w1.covariance, np.zeros((3, 3))) and not checks2
    assert np.allclose(w2.covariance, np.eye(3) * 0.25)
    refs.points.append(refs2.point("W1"))
    refs.set_world("T1", (7, 8, 9), at="t0")  # typed: covariance not given
    save_references(tmp_path, refs)
    back = load_references(tmp_path)
    assert back.point("T1").world.covariance is None
    assert np.array_equal(back.point("W1").world.covariance, np.zeros((3, 3)))
    assert all(o.covariance is None for o in back.point("T1").observations)
    doc = read_project_json(tmp_path / "objects" / "references.json")
    assert "covariance" not in doc["points"][0]["world"] and doc["points"][1]["world"]["covariance"] == [[0.0] * 3] * 3
    assert back.edits == [{"at": "t0", "op": "set world", "target": "T1", "before": None,
                           "after": {"xyz": [7.0, 8.0, 9.0], "use": "none"}}]
    with pytest.raises(ValueError):
        World((0, 0, 0), None, "uncertain")  # used with its uncertainty: needs one


@pytest.fixture
def imported_cone_table(tmp_path):
    text = ("scan,marker,x,y,z,use,class,note\n"
            "scan_1a,T1,-827.6270,133.5620,409.7990,true,cone,scan_1 → scan_1a\n"
            "scan_8,T1,1.0,2.0,3.0,true,cone,\n"
            "scan_8,T1,1.0,2.0,3.0,true,cone,\n"  # repeated reading
            "scan_99,T2,1,2,3,true,cone,\n"  # unknown scan
            "scan_8,T3,1,abc,3,true,cone,\n"  # not a number
            "scan_8,T4,1,2,3,false,cone,\n")  # tied to nothing
    p = tmp_path / "cones_import.csv"
    p.write_text(text, encoding="utf-8")
    return import_table(p, scans=["scan_1a", "scan_8"], known_ids={"T1", "T3"})


def test_cone_table_keeps_the_valid_rows(imported_cone_table):
    refs, _ = imported_cone_table
    assert [p.name for p in refs.points] == ["T1", "T4"]
    t1 = refs.point("T1")
    assert [observation.scan for observation in t1.observations] == ["scan_1a", "scan_8", "scan_8"]
    assert t1.observations[0].xyz == (-827.627, 133.562, 409.799)
    assert t1.observations[0].source == "cones_import.csv:2" and t1.world is None
    assert refs.point("T4").observations[0].use is False


def test_lists_unimportable_cone_rows(imported_cone_table):
    """Cone table reports the lines that cannot be imported."""
    _, checks = imported_cone_table
    errors = {c.row: c.text for c in checks if c.level == "error"}
    assert errors.keys() == {5, 6}
    assert "unknown scan" in errors[5] and "not a number" in errors[6]


def test_warns_about_disconnected_cones(imported_cone_table):
    """Cone table warns about unconnected observations."""
    _, checks = imported_cone_table
    assert any(c.row == 7 and "tied to no marker" in c.text for c in checks)


# ---------------------------------------------------------------------- runs


def _scanned_solution(project, identity, **metadata):
    scans = project / INPUTS["scans"]
    references = project / INPUTS["references"]
    observation_files = {scans: scans.read_bytes(), references: None}
    observed = InputSnapshot(project, observation_files).observation_versions()
    return record_solution(identity, {}, adjustment_id=identity, observation_versions=observed, **metadata)


def test_solution_detects_changed_inputs(tmp_path):
    """A solution knows when its inputs changed."""
    save_scans(tmp_path, ScanSet([Scan("a", "input.ply")]))
    run = _scanned_solution(tmp_path, "r1", note="first")
    save_solution(tmp_path, run)
    (back,) = load_solutions(tmp_path)
    assert check_solution(tmp_path, back)[0] is False
    with pytest.raises(FileExistsError):
        save_solution(tmp_path, run)
    path = tmp_path / INPUTS["scans"]
    path.write_text(json.dumps(json.loads(path.read_bytes()), indent=1))
    assert not check_solution(tmp_path, back)[0]
    save_references(tmp_path, References())
    path.write_text("{broken")
    st = {c.input: c.status for c in check_solution(tmp_path, back)[1]}
    assert (st["references"], st["scans"]) == ("changed", "unreadable")
    with pytest.raises(ValueError):
        record_solution("r2", {"scans": {"error": "invalid record"}})
    path.unlink()
    save_scans(tmp_path, ScanSet([Scan("a", "input.ply")]))
    (tmp_path / INPUTS["references"]).unlink()
    other = _scanned_solution(tmp_path, "r2", id="not this", version=99, created="nor this")
    save_solution(tmp_path, other)
    assert [r.id for r in load_solutions(tmp_path)] == ["r1", "r2"]  # side by side: no parent
    assert not check_solution(tmp_path, load_solutions(tmp_path)[1])[0]


def test_earlier_solutions_are_refused(tmp_path):
    """Opening refuses earlier solutions and leaves their files untouched."""
    folder = tmp_path / "objects"
    old = folder / "runs" / "r0001.json"
    old.parent.mkdir(parents=True)
    names = folder / "run_names.json"
    record = b'{"version": 1, "id": "r0001", "created": "2026-12-01T00:00:00+00:00", "inputs": {}}'
    old.write_bytes(record)
    names.write_text('{"names": {"r0001": "base"}}')
    with pytest.raises(UnsupportedRecord, match="unsupported record layout"):
        load_solutions(tmp_path)
    assert not (folder / "solutions").is_dir()
    assert old.read_bytes() == record
    assert not (folder / "solutions").exists()


def test_records_versions_as_read(tmp_path):
    """A run keeps the observation values from its own input snapshot."""
    save_scans(tmp_path, ScanSet([Scan("a", "input.ply")]))
    run = _scanned_solution(tmp_path, "r1")
    save_scans(tmp_path, ScanSet([Scan("a", "replacement.ply")]))
    stale, checks = check_solution(tmp_path, run)
    assert stale and {c.input for c in checks if c.status == "changed"} == {"scans"}


def test_cloudet_objects_shows_a_project(tmp_path, capsys):
    """The CLI on a test project (no objects.json, no run record): it reads, prints and writes nothing."""
    root = tmp_path
    save_scans(root, ScanSet([Scan("a", "scan.ply", fixed=True)]))
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_plane(scan_dir(root, "a"), 0, "floor", points, None, None, None,
               fit_summary={"plane": {"normal": [0, 0, 1], "d": 0, "status": "ok"}})
    csv = tmp_path / "photo.csv"
    csv.write_text("name,x,y,z,sx,sy,sz\n" + "".join(f"{n},{x:.3f},{y:.3f},{z:.3f},0.1,0.1,0.1\n"
                                                    for n, (x, y, z) in named_photo_points().items()))
    def state():
        return {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()} | \
            {str(p): "dir" for p in root.rglob("*") if p.is_dir()}

    before = state()
    assert main(["objects", str(root), "--photogrammetry", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "== Objects › faces › sources" in out and "Objects: none saved" in out
    assert "Block One  [BL1]" not in out
    assert "== Mark planes:" in out and "== Solutions" in out and "no solution record" in out
    assert state() == before  # no file written, changed or touched


def _with_regions():
    objs = sample_objects(named_photo_points())
    for fid, r in (("BOX_L", np.arange(0, 10)), ("BOX_U", np.arange(500, 503))):
        add_pick(objs, route_pick(objs, PickInfo("s1", r), {}, add_to=fid), PickInfo("s1", r))
    return objs


@pytest.fixture
def faces_with_case_collisions():
    objs = _with_regions()
    a = objs.add_face(Face("fj_U", "U"))
    b = objs.add_face(Face("fj_u", "u"))
    return objs, a, b


def test_face_ids_ignore_case(faces_with_case_collisions):
    """Face identifiers are unique ignoring case."""
    _, first, second = faces_with_case_collisions
    assert (first.id, second.id) == ("fj_U", "fj_u_2")


def test_distinct_face_ids_keep_own_regions(tmp_path, faces_with_case_collisions):
    """Case distinct faces keep separate pick regions."""
    objs, a, b = faces_with_case_collisions
    for f, r in ((a, np.arange(7)), (b, np.arange(100, 104))):
        add_pick(objs, route_pick(objs, PickInfo("s__1", r), {}, add_to=f.id), PickInfo("s__1", r))
    save_objects(tmp_path, objs)
    back = load_objects(tmp_path)
    for fid, r in (("BOX_L", np.arange(10)), ("BOX_U", np.arange(500, 503)), ("fj_U", np.arange(7)),
                   ("fj_u_2", np.arange(100, 104))):
        (src,) = back.face(fid).sources
        np.testing.assert_array_equal(src.region, r)


def test_save_rejects_case_collisions(tmp_path, faces_with_case_collisions):
    """Saving refuses case colliding face ids."""
    objs, *_ = faces_with_case_collisions
    objs.face("fj_u_2").id = "FJ_U"  # by hand: two ids differing in case only
    with pytest.raises(ValueError, match="ignoring case"):
        save_objects(tmp_path, objs)


@pytest.fixture
def edited_regions(tmp_path):
    objs = _with_regions()
    save_objects(tmp_path, objs)
    old = object_catalogue_payload(load_objects(tmp_path))
    for fid in ("BOX_L", "BOX_U"):  # both regions change
        add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(20, 30)), {}, add_to=fid), PickInfo("s1", np.arange(20, 30)))
    return objs, old


@pytest.fixture
def interrupted_regions(tmp_path, monkeypatch, edited_regions):
    objs, old = edited_regions
    real, calls = np.save, []

    def failing(fh, a, *k, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(fh, a, *k, **kw)

    monkeypatch.setattr(np, "save", failing)
    with pytest.raises(OSError):
        save_objects(tmp_path, objs)
    monkeypatch.setattr(np, "save", real)
    return objs, old


def test_interruption_keeps_prior_generation(tmp_path, interrupted_regions):
    """Interrupted save preserves the previous generation."""
    _, old = interrupted_regions
    assert object_catalogue_payload(load_objects(tmp_path)) == old  # the old file, with the regions it was written with


def test_retry_keeps_only_new_generation(tmp_path, interrupted_regions):
    """Retrying save keeps only the new pick generation."""
    objs, _ = interrupted_regions
    save_objects(tmp_path, objs)  # done: the new one, the old regions removed
    assert len(list(glob_files(tmp_path / "objects" / "picks", "*.npy"))) == 2
    np.testing.assert_array_equal(load_objects(tmp_path).face("BOX_U").sources[0].region,
                                  np.union1d(np.arange(500, 503), np.arange(20, 30)))


def test_load_rejects_changed_pick_data(tmp_path, interrupted_regions):
    """Loading refuses a changed region file."""
    objs, _ = interrupted_regions
    save_objects(tmp_path, objs)
    f = next(glob_files(tmp_path / "objects" / "picks", "*.npy"))
    np.save(f, np.arange(3))
    with pytest.raises(ValueError, match="not the one objects.json was written with"):
        load_objects(tmp_path)


def test_invalid_split_keeps_original():
    """A split with wrong arguments changes nothing."""
    objs = sample_objects(named_photo_points())
    objs.add_face(Face("BL1_existing", "existing"), "BL1")
    add_pick(objs, route_pick(objs, PickInfo("s1", np.arange(5)), {}, add_to="BL1_D"), PickInfo("s1", np.arange(5)))
    parts = [level["photo"] for level in objs.proposals[0]["levels"]]
    before = object_catalogue_payload(objs)
    for kw in ({"names": ["only"]}, {"picks_to": 2}, {"picks_to": -1}, {"names": ["a", "a"]},
               {"names": ["existing", "x"]}):  # a name another face of Block One has
        with pytest.raises(ValueError):
            objs.photo_split_parts("BL1_D", parts, **kw)
        assert object_catalogue_payload(objs) == before, kw


def _split_top(objects):
    proposal = {"face": "top", "levels": [{"photo": ["pic-a"]}, {"photo": ["pic-b"]}]}
    return record_level_split(objects, "top", proposal)


@pytest.mark.parametrize("command", ["split face", "undo split"])
def test_embedded_split_history_refuses_reads_and_overwrites_before_touching_picks(tmp_path, command):
    catalogue = Objects(unassigned=[Face("other", "Other", sources=[Source("pick", "scan", region=np.arange(3))])])
    path = save_objects(tmp_path, catalogue)
    body = read_record(path, OBJECTS)["body"]
    obsolete = edit_entry(command, "top", {"original": {"face": body["unassigned"][0]}}, {})
    write_record(path, OBJECTS, {**body, "edits": [obsolete]}, root=tmp_path, backup_previous=True)
    assert previous_record_path(path).is_file()
    files = {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()}
    replacement = Objects(unassigned=[Face("new", "New", sources=[Source("pick", "scan", region=np.arange(3, 6))])])
    reason = "unsupported embedded split history"

    for read in (load_objects, load_object_listing):
        with pytest.raises(UnsupportedRecord, match=reason):
            read(tmp_path)
    with pytest.raises(UnsupportedRecord, match=reason):
        load_payload(path, OBJECTS)
    with pytest.raises(UnsupportedRecord, match=reason):
        save_objects(tmp_path, replacement)
    with pytest.raises(UnsupportedRecord, match=reason):
        edit_objects(tmp_path, "undo split", "top")
    assert {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()} == files


def test_unsaved_embedded_split_does_not_create_pick_or_catalogue_files(tmp_path):
    objects = Objects(unassigned=[Face("top", "Top", sources=[Source("pick", "scan", region=np.arange(3))])],
                      edits=[edit_entry("split face", "top", {}, {})])
    with pytest.raises(UnsupportedRecord, match="unsupported embedded split history"):
        save_objects(tmp_path, objects)
    assert not objects_path(tmp_path).parent.exists()


def test_catalogue_refuses_old_level_proposal_before_writing_picks(tmp_path):
    objects = Objects(unassigned=[Face("top", "Top", photo=("P1", "P2"),
                                      sources=[Source("pick", "scan", region=np.arange(3))])])
    path = save_objects(tmp_path, objects)
    current = read_record(path, OBJECTS)["body"]
    proposal = {"face": "top", "levels": [{"photo": ["P1"]}, {"photo": ["P2"]}], "parts": [["P1"], ["P2"]]}
    write_record(path, OBJECTS, {**current, "proposals": [proposal]}, root=tmp_path)
    before = {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()}
    replacement = Objects(unassigned=[Face("different", "Different", sources=[Source("pick", "scan", region=np.arange(3, 6))])])

    for read in (load_objects, load_object_listing):
        with pytest.raises(UnsupportedRecord, match="unsupported parts list"):
            read(tmp_path)
    with pytest.raises(UnsupportedRecord, match="unsupported parts list"):
        save_objects(tmp_path, replacement)
    replacement.proposals = [proposal]
    with pytest.raises(UnsupportedRecord, match="unsupported parts list"):
        save_objects(tmp_path, replacement)
    assert {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()} == before


def test_direct_catalogue_replacement_can_repair_unreadable_current_face(tmp_path):
    objects = Objects(unassigned=[Face("top", "Top")])
    path = save_objects(tmp_path, objects)
    document = read_record(path, OBJECTS)["body"]
    document["unassigned"].append({**document["unassigned"][0], "name": "Duplicate identity"})
    write_record(path, OBJECTS, document, root=tmp_path, backup_previous=True)
    backup = previous_record_path(path).read_bytes()
    with pytest.raises(ValueError, match="two faces with one id"):
        load_objects(tmp_path)
    save_objects(tmp_path, objects)
    assert load_objects(tmp_path).face("top").name == "Top"
    assert previous_record_path(path).read_bytes() == backup


def test_undo_split_restores_original(tmp_path):
    """Undo split restores the original face."""
    objects = Objects()
    left = objects.add_object("Left")
    right = objects.add_object("Right")
    original = Face("top", "Top", direction="T", photo=("pic-a", "pic-b"),
                    sources=[Source("pick", "scan", region=np.array([1, 2, 8]))],
                    made={"by": "measured"}, assumed_error_mm=0.05, excluded_photo=("pic-b",))
    objects.add_face(original, left.id)
    save_objects(tmp_path, objects)
    split, regions = _split_top(objects)
    save_objects(tmp_path, objects, action=split, additional_regions=regions)
    for identity in split.values["receipt"]["after"]["faces"]:
        edit_objects(tmp_path, "move face", identity, right.id)
    records = objects_path(tmp_path), operation_history_path(tmp_path)
    split_bytes = tuple(path.read_bytes() for path in records)
    with capture_project_edit(tmp_path) as captured:
        edit_objects(tmp_path, "undo split", "top")
    restored_bytes = tuple(path.read_bytes() for path in records)
    captured.restore_records(undo=True)
    assert tuple(path.read_bytes() for path in records) == split_bytes
    captured.restore_records(undo=False)
    assert tuple(path.read_bytes() for path in records) == restored_bytes
    loaded = load_objects(tmp_path)
    restored = loaded.face("top")
    operation = read_operation_history(tmp_path).operations[-1]
    assert operation.values["split"] == split.identity and "receipt" not in operation.values
    assert (loaded.owner("top").id, restored.made, restored.assumed_error_mm, restored.excluded_photo) == (
        left.id, original.made, original.assumed_error_mm, original.excluded_photo)
    np.testing.assert_array_equal(restored.sources[0].region, original.sources[0].region)


def test_undo_split_refuses_a_changed_pick(tmp_path):
    objects = Objects(unassigned=[Face("top", "Top", photo=("pic-a", "pic-b"),
                                      sources=[Source("pick", "scan", region=np.array([1, 2, 8]))])])
    save_objects(tmp_path, objects)
    split, regions = _split_top(objects)
    save_objects(tmp_path, objects, action=split, additional_regions=regions)
    first, second = split.values["receipt"]["after"]["faces"]
    face = objects.face(first)
    previous = tuple(face.sources)
    face.sources = [Source("pick", "scan", region=np.array([9, 10, 11]))]
    pick, regions = record_measured_pick(face, previous, {"scan": 3}, None, created=False, replacing=True)
    save_objects(tmp_path, objects, action=pick, additional_regions=regions)
    with pytest.raises(ValueError, match="sources changed"):
        edit_objects(tmp_path, "undo split", "top")
    assert [face.id for face in load_objects(tmp_path).unassigned] == [first, second]
    assert len(list(glob_files(tmp_path / "objects" / "picks", "*.npy"))) == 2


def test_recreated_name_gets_a_distinct_id():
    catalogue = Objects()
    previous = record_catalogue_command(catalogue, "new face", None, "Panel")
    catalogue.delete_face(previous.creates[0].removeprefix("face:"))

    current = record_catalogue_command(catalogue, "new face", None, "Panel")

    assert current.creates != previous.creates


@pytest.fixture
def restricted_photo_split():
    source = Source("pick", "scan", region=np.array([1, 2, 8]))
    restriction = FaceExclusion("Outside the surface")
    choices = FaceDecisions(excluded_scans={"scan": restriction}, scope=(source,), scope_photo=("pic-a",))
    original = Face("top", "Top", photo=("pic-a", "pic-b"), sources=[source], decisions=choices)
    catalogue = Objects(unassigned=[original])
    split, regions = _split_top(catalogue)
    receipt = split.values["receipt"]
    first, second = map(catalogue.face, receipt["after"]["faces"])
    return catalogue, first, second, receipt, regions


def test_photo_split_keeps_scan_exclusion(restricted_photo_split):
    _, first, second, _, _ = restricted_photo_split
    assert tuple(first.decisions.excluded_scans) == ("scan",)
    assert not second.decisions.excluded_scans


def test_undo_split_keeps_later_decisions(restricted_photo_split):
    catalogue, first, _, receipt, regions = restricted_photo_split
    first.decisions = replace(first.decisions, scope_photo=())

    with pytest.raises(ValueError, match="Measure options changed"):
        catalogue.restore_split_parts(receipt, regions=regions)


def test_restore_requires_the_original_face_record(restricted_photo_split):
    catalogue, first, second, receipt, regions = restricted_photo_split
    del receipt["before"]["original"]
    with pytest.raises(ValueError, match="does not record the original face"):
        catalogue.restore_split_parts(receipt, regions=regions)
    assert catalogue.unassigned == [first, second]


@pytest.fixture
def matching_face_labels():
    objs = Objects()
    objs.add_object("Block One", oid="BL1")
    objs.add_object("BOX", oid="BOX")
    block_side = objs.add_face(Face("D", "D"), "BL1")
    box_face = objs.add_face(Face("D", "D"), "BOX")
    other = objs.add_face(Face("U", "U"), "BOX")
    detached = objs.add_face(Face("loose", "D"))
    return objs, block_side, box_face, other, detached


def test_face_name_can_repeat_across_owners(matching_face_labels):
    """Same face name is valid in different objects."""
    objs, block_side, box_face, _, _ = matching_face_labels
    assert block_side.id != box_face.id and not objs.problems()


@pytest.mark.parametrize("operation, owner", [
    ("add", "Block One"), ("rename", "BOX"), ("move", "BOX"), ("unassign", "Unassigned"),
])
def test_name_conflict_keeps_original(matching_face_labels, operation, owner):
    """Conflicting face changes leave the model intact."""
    objs, block_side, _, other, _ = matching_face_labels
    before = object_catalogue_payload(objs)
    with pytest.raises(ValueError, match=owner):
        if operation == "add":
            objs.add_face(Face("block_duplicate", "D"), "BL1")
        elif operation == "rename":
            objs.rename_face(other.id, "D")
        elif operation == "move":
            objs.move_face(block_side.id, "BOX")
        else:
            objs.move_face(block_side.id, None)
    assert object_catalogue_payload(objs) == before


@pytest.fixture
def saved_face_labels(tmp_path, matching_face_labels):
    objs, block_side, box_face, other, detached = matching_face_labels
    objs.move_face(other.id, "BL1")
    objs.rename_face(other.id, "upstream")
    save_objects(tmp_path, objs)
    return load_objects(tmp_path), block_side, box_face, other, detached


def test_roundtrip_keeps_face_names_scoped(saved_face_labels):
    saved, block_side, box_face, other, detached = saved_face_labels
    assert saved.face(block_side.id).name == saved.face(box_face.id).name == saved.face(detached.id).name == "D"
    assert saved.owner(other.id).id == "BL1"


def test_reports_owner_of_conflicting_faces(saved_face_labels):
    """Model check names the object with conflicting faces."""
    saved, *_ = saved_face_labels
    saved.object("BL1").faces.append(Face("duplicate", "D"))
    assert any("Block One" in issue and "two faces named 'D'" in issue for issue in saved.problems())


def test_unassigned_is_a_reserved_name():
    """Renaming an object cannot use the unassigned name."""
    objects = Objects()
    original = objects.add_object("Holder")
    with pytest.raises(ValueError, match="Unassigned is reserved"):
        objects.rename_object(original.id, " unassigned ")
    assert original.name == "Holder"
