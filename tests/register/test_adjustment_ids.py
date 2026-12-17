"""Keep the saved identity of an adjustment across its published records."""

import subprocess
import sys
from struct import unpack_from
from zipfile import ZipFile

import numpy as np
import pytest

from cloudet.data.checks import leave_one_out_path
from cloudet.data.files import PROJECT_UPDATE_DIR, file_digest
from cloudet.data.formats import COMPLETE, SOLUTION, TRANSFORMS, load_payload, store_payload
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.pose_files import read_pose_snapshot, read_project_pose_snapshot
from cloudet.data.records import InvalidRecord, read_record, write_record
from cloudet.data.registration_files import (
    covariance_path, load_registration, pending_previous, perfect_photogrammetry_path, previous_dir, transforms_path,
)
from cloudet.data.solution_catalogue import keep_in_use, rename_solution, solution_doc, solution_names
from cloudet.data.solutions import load_solution_entry, load_solutions, solutions_dir
from cloudet.data.survey.paths import result_path
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.register import results
from cloudet.register.loo import CheckOptions, leave_one_out
from cloudet.register.photo_share import load_perfect_photogrammetry_pose
from cloudet.register.results import restore_previous, use_in_measure, use_kept
from tests.support.face_gap_testbed import write_fitted_face_project
from tests.support.photo_network_testbed import PHOTO_SETTINGS
from tests.support.reference_testbed import HELD, saved_reference_project
from tests.support.survey_testbed import fixed_adjustment, opposing_scans_project, picked_project


def _replace_archive_id(path, identity):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if identity is None:
        arrays.pop("adjustment_id")
    else:
        arrays["adjustment_id"] = np.array(identity)
    np.savez(path, **arrays)


@pytest.fixture
def two_adjustments(tmp_path):
    opposing_scans_project(tmp_path)
    fixed_adjustment(tmp_path, "3", translations={"scan": (0, 0, 0), "other": (0, 0, 0)})
    return tmp_path


@pytest.mark.parametrize("value", [None, "", " \t", 3, False, ["3"]])
def test_saved_transform_and_solution_require_real_string_ids(two_adjustments, value):
    root = two_adjustments
    transform = transforms_path(root)
    solution = solutions_dir(root) / "s0001.json"
    for path, kind in ((transform, TRANSFORMS), (solution, SOLUTION)):
        good = path.read_bytes()
        payload = load_payload(path, kind)
        document = read_record(path, kind)
        if value is None:
            payload.pop("adjustment_id")
            document["body"].pop("adjustment_id")
        else:
            payload["adjustment_id"] = value
            document["body"]["adjustment_id"] = value
        with pytest.raises(InvalidRecord, match="adjustment ID"):
            store_payload(path, kind, payload, root=root)
        assert path.read_bytes() == good
        write_record(path, kind, document["body"], root=root, inputs=document["inputs"])
        before = path.read_bytes()
        with pytest.raises(InvalidRecord, match="adjustment ID"):
            load_payload(path, kind)
        assert path.read_bytes() == before


@pytest.mark.parametrize("value", [None, "", " ", 3, ["3"], "another"])
def test_measure_and_check_refuse_an_unpaired_covariance(two_adjustments, value):
    root = two_adjustments
    run_survey(root)
    recorded = load_active_survey(root)
    result = result_path(root, "3")
    assert recorded.solution.identity == "3" and recorded.is_current
    original = result.read_bytes()
    _replace_archive_id(covariance_path(root), value)
    covariance = covariance_path(root).read_bytes()

    with pytest.raises(InvalidRecord, match="adjustment"):
        read_pose_snapshot(root)
    with pytest.raises(InvalidRecord, match="adjustment"):
        run_survey(root)
    with pytest.raises(InvalidRecord, match="adjustment"):
        leave_one_out(root, HELD, options=CheckOptions(save=True))

    assert not load_active_survey(root).is_current
    assert result.read_bytes() == original and covariance_path(root).read_bytes() == covariance
    assert not (transforms_path(root).parent / "checks").exists()


@pytest.mark.parametrize("damage", ["other ID", "unreadable", "missing", "broken ZIP", "empty", "raw ID member"])
def test_check_refuses_changed_covariance_before_publication(tmp_path, damage):
    root = saved_reference_project(tmp_path, match_stickers=False)
    identity = load_registration(root)["adjustment_id"]
    check = leave_one_out_path(root, identity)
    leave_one_out(root, HELD)
    before = check.read_bytes()
    covariance = covariance_path(root)
    observed = []

    def after_computation(stage, _fraction):
        if stage != "done":
            return
        observed.append(stage)
        if damage == "other ID":
            _replace_archive_id(covariance, "another")
        elif damage == "unreadable":
            covariance.write_bytes(b"not a covariance archive")
        elif damage == "missing":
            covariance.unlink()
        elif damage == "broken ZIP":
            covariance.write_bytes(b"PK\x03\x04Incomplete ZIP")
        elif damage == "empty":
            covariance.write_bytes(b"")
        else:
            with ZipFile(covariance, "w") as archive:
                archive.writestr("adjustment_id.npy", identity.encode("utf-8"))

    with pytest.raises(InvalidRecord, match="adjustment"):
        leave_one_out(root, HELD, progress=after_computation)
    assert observed == ["done"] and check.read_bytes() == before

    with pytest.raises(InvalidRecord, match="adjustment"):
        leave_one_out(root, HELD, save=False)
    if damage in ("broken ZIP", "empty", "raw ID member"):
        with pytest.raises(InvalidRecord, match="adjustment"):
            read_pose_snapshot(root)


def test_kept_transform_and_record_ids_must_both_be_explicit_and_match(two_adjustments):
    root = two_adjustments
    kept_path = transforms_path(root, "s0001")
    document = load_registration(root, "s0001")
    store_payload(kept_path, TRANSFORMS, {**document, "adjustment_id": "another"}, root=root)
    live = transforms_path(root), covariance_path(root)
    before = tuple(path.read_bytes() for path in live)

    assert load_solution_entry(root, "s0001").extra["adjustment_id"] == "first"
    with pytest.raises(ValueError, match="another adjustment than its record's"):
        solution_doc(root, "s0001")
    with pytest.raises(ValueError, match="another adjustment than its record's"):
        use_in_measure(root, "s0001")
    assert tuple(path.read_bytes() for path in live) == before


def test_switch_and_restore_validate_the_archived_covariance_before_writing(two_adjustments):
    root = two_adjustments
    live = transforms_path(root), covariance_path(root)
    before = tuple(path.read_bytes() for path in live)
    kept_covariance = covariance_path(root, "s0001")
    retained = kept_covariance.read_bytes()
    _replace_archive_id(kept_covariance, ["first"])

    with pytest.raises(InvalidRecord, match="adjustment ID"):
        use_in_measure(root, "s0001")
    assert tuple(path.read_bytes() for path in live) == before
    assert not previous_dir(root).exists()

    kept_covariance.write_bytes(retained)
    assert use_in_measure(root, "s0001")["adjustment_id"] == "first"
    assert restore_previous(root)["adjustment_id"] == "3"
    assert tuple(path.read_bytes() for path in live) == before
    assert use_in_measure(root, "s0001")["adjustment_id"] == "first"
    archive = previous_dir(root)
    stored = archive / "covariance.npz"
    receipt = archive / "complete.json"
    _replace_archive_id(stored, 3)
    manifest = load_payload(receipt, COMPLETE)
    manifest["files"][stored.name] = file_digest(stored)
    store_payload(receipt, COMPLETE, manifest, root=root)
    evidence = (*live, archive / "transforms.json", stored, receipt)
    before_refusal = tuple(path.read_bytes() for path in evidence)

    with pytest.raises(InvalidRecord, match="adjustment ID"):
        restore_previous(root)
    assert tuple(path.read_bytes() for path in evidence) == before_refusal
    assert read_pose_snapshot(root).registration["adjustment_id"] == "first"


def test_switch_returns_verified_payload(two_adjustments, monkeypatch):
    root = two_adjustments
    expected = read_pose_snapshot(root, "s0001").registration
    read = results.load_registration

    def read_before_switch(project, name=""):
        document = read(project, name)
        if not name and document == expected:
            raise OSError("The newly installed file could not be read again.")
        return document

    monkeypatch.setattr(results, "load_registration", read_before_switch)
    assert use_in_measure(root, "s0001") == expected
    assert read_pose_snapshot(root).registration == expected
    assert read_operation_history(root).operations[-1].kind == "register.solution.use"


@pytest.mark.parametrize("recorded", [False, True], ids=["direct", "history"])
def test_switch_uses_recovered_adjustments(two_adjustments, recorded):
    root = two_adjustments
    source = root / "interrupted"
    fixed_adjustment(source, "interrupted-active", height=2.)
    fixed_adjustment(source, "interrupted-choice", name="s0001", height=3.)
    active = transforms_path(root), covariance_path(root)
    kept = transforms_path(root, "s0001"), covariance_path(root, "s0001")
    saved_active = [path.read_bytes() for path in active]
    saved_choice = [path.read_bytes() for path in kept]
    writer = """
from pathlib import Path
import os, sys
from cloudet.data.files import copy_atomic
from cloudet.data.project_updates import project_update
from cloudet.data.registration_files import covariance_path, transforms_path

root, source = map(Path, sys.argv[1:])
copies = {path_for(root, name): path_for(source, name)
          for path_for in (transforms_path, covariance_path) for name in ("", "s0001")}
with project_update(root, tuple(copies)):
    for target, incoming in copies.items():
        copy_atomic(incoming, target)
    os._exit(23)
"""
    result = subprocess.run([sys.executable, "-B", "-c", writer, str(root), str(source)], check=False)
    assert result.returncode == 23
    assert (root / PROJECT_UPDATE_DIR).is_dir()
    assert load_registration(root)["adjustment_id"] == "interrupted-active"
    assert load_registration(root, "s0001")["adjustment_id"] == "interrupted-choice"

    switch = use_in_measure if recorded else use_kept
    assert switch(root, "s0001")["adjustment_id"] == "first"
    assert not (root / PROJECT_UPDATE_DIR).exists()
    assert [path.read_bytes() for path in (*active, *kept)] == saved_choice * 2
    assert [(previous_dir(root) / path.name).read_bytes() for path in active] == saved_active
    if recorded:
        action = read_operation_history(root).operations[-1]
        assert action.kind == "register.solution.use"
        assert action.targets == ("solution:s0001", "adjustment:first")
        assert action.values["previous_adjustment"] == "3"
    else:
        assert not operation_history_path(root).exists()


@pytest.mark.parametrize("named", [False, True])
def test_keeping_the_active_files_does_not_make_mismatched_covariance_usable(two_adjustments, named):
    root = two_adjustments
    _replace_archive_id(covariance_path(root), "another")
    former = transforms_path(root).read_bytes(), covariance_path(root).read_bytes()
    if named:
        kept = keep_in_use(root)
        rename_solution(root, kept.id, "Retained current adjustment")
        assert solution_names(root)[kept.id] == "Retained current adjustment"

    assert use_in_measure(root, "s0001")["adjustment_id"] == "first"
    kept, = (row for row in load_solutions(root) if row.extra["adjustment_id"] == "3")
    retained = transforms_path(root, kept.id), covariance_path(root, kept.id)
    previous = previous_dir(root) / "transforms.json", previous_dir(root) / "covariance.npz"
    assert tuple(path.read_bytes() for path in retained) == former
    assert tuple(path.read_bytes() for path in previous) == former
    assert [action.kind for action in read_operation_history(root).operations][1:] == (
        ["register.solution.rename", "register.solution.use"] if named else ["register.solution.use"])
    saved = (*retained, *previous, transforms_path(root), covariance_path(root), operation_history_path(root))
    before = tuple(path.read_bytes() for path in saved)

    for use in (lambda: use_in_measure(root, kept.id), lambda: restore_previous(root),
                lambda: run_survey(root, solution=kept.id),
                lambda: leave_one_out(root, HELD, name=kept.id, save=False)):
        with pytest.raises(InvalidRecord, match="different adjustments"):
            use()

    assert tuple(path.read_bytes() for path in saved) == before


@pytest.mark.parametrize("published", [False, True])
def test_interrupted_restore_distinguishes_retaining_invalid_files_from_reinstalling_them(two_adjustments, published):
    root = two_adjustments
    use_in_measure(root, "s0001")
    _replace_archive_id(covariance_path(root), "another")
    assert results._stage_current(root)
    previous = previous_dir(root)
    staging = previous.with_name("previous.new")
    names = ("transforms.json", "covariance.npz", "complete.json")
    staged = tuple((staging / name).read_bytes() for name in names)
    former = tuple((previous / name).read_bytes() for name in names)
    current = transforms_path(root), covariance_path(root)
    if published:
        results._install(previous, current[0].parent, results._verified(previous))
        active = tuple(path.read_bytes() for path in current)
        results.recover_registration_on_open(root, editable=True)
        assert not pending_previous(root)
        assert tuple((previous / name).read_bytes() for name in names) == staged
        assert read_pose_snapshot(root).registration["adjustment_id"] == "3"
        with pytest.raises(InvalidRecord, match="different adjustments"):
            restore_previous(root)
    else:
        active = tuple(path.read_bytes() for path in current)
        with pytest.raises(InvalidRecord, match="different adjustments"):
            results.recover_registration_on_open(root, editable=True)
        assert pending_previous(root)
        assert tuple((staging / name).read_bytes() for name in names) == staged
        assert tuple((previous / name).read_bytes() for name in names) == former
    assert tuple(path.read_bytes() for path in current) == active


def test_actual_adjustment_publishes_the_same_id_to_main_and_photo_archives(tmp_path):
    root = write_fitted_face_project(tmp_path, photo=True)
    snapshot = read_pose_snapshot(root)
    assert snapshot.registration["converged"]
    identity = snapshot.registration["adjustment_id"]
    auxiliary = perfect_photogrammetry_path(root)
    for path in (covariance_path(root), auxiliary):
        with np.load(path, allow_pickle=False) as saved:
            adjustment = saved["adjustment_id"]
            assert adjustment.shape == () and adjustment.dtype.kind == "U" and adjustment.item() == identity
    assert snapshot.matches(snapshot.registration)
    assert not snapshot.matches({**snapshot.registration, "adjustment_id": ""})
    perfect, reason = load_perfect_photogrammetry_pose(root, snapshot)
    assert perfect is not None and not reason

    _replace_archive_id(auxiliary, [identity])
    before = auxiliary.read_bytes()
    perfect, reason = load_perfect_photogrammetry_pose(root, snapshot)

    assert perfect is None and reason == "the saved covariance is of another registration (adjust again)"
    assert auxiliary.read_bytes() == before
    assert read_pose_snapshot(root).registration["adjustment_id"] == identity


def _damage_zip_member(path, member):
    with ZipFile(path) as archive:
        item = archive.getinfo(member)
    contents = bytearray(path.read_bytes())
    names, extras = unpack_from("<HH", contents, item.header_offset + 26)
    contents[item.header_offset + 30 + names + extras + item.compress_size - 1] ^= 1
    path.write_bytes(contents)


@pytest.mark.parametrize("member", ["covariance.npy", "origin.npy"])
def test_valid_id_does_not_hide_a_damaged_covariance_member(tmp_path, member):
    root = write_fitted_face_project(tmp_path, photo=True)
    snapshot = read_pose_snapshot(root)
    current = snapshot.registration["adjustment_id"]
    auxiliary = perfect_photogrammetry_path(root)
    assert load_perfect_photogrammetry_pose(root, snapshot)[0] is not None
    _damage_zip_member(auxiliary, member)
    prior_auxiliary = auxiliary.read_bytes()
    perfect, reason = load_perfect_photogrammetry_pose(root, snapshot)
    assert perfect is None and "cannot read the saved covariance" in reason and member in reason
    assert auxiliary.read_bytes() == prior_auxiliary

    main = covariance_path(root)
    _damage_zip_member(main, member)
    prior_main = main.read_bytes()
    with pytest.raises(InvalidRecord, match=f"saved covariance: .*{member}"):
        read_pose_snapshot(root)
    assert leave_one_out(root, PHOTO_SETTINGS, save=False)["adjustment_id"] == current
    assert main.read_bytes() == prior_main

    previous = previous_dir(root)
    archived = previous / main.name
    _damage_zip_member(archived, member)
    manifest_path = previous / "complete.json"
    manifest = load_payload(manifest_path, COMPLETE)
    manifest["files"][archived.name] = file_digest(archived)
    store_payload(manifest_path, COMPLETE, manifest, root=root)
    targets = (transforms_path(root), main, auxiliary, archived, manifest_path)
    before = tuple(path.read_bytes() for path in targets)
    with pytest.raises(InvalidRecord, match=f"saved covariance: .*{member}"):
        restore_previous(root)
    assert tuple(path.read_bytes() for path in targets) == before


def test_unregistered_single_scan_keeps_its_fixed_pose_and_measurement(tmp_path):
    picked_project(tmp_path)
    snapshot = read_project_pose_snapshot(tmp_path)
    assert snapshot.fixed_scan == "scan" and snapshot.registration["adjustment_id"] == "scan-scan"
    assert run_survey(tmp_path).measurement.solution.identity == "scan-scan"
    assert load_active_survey(tmp_path).is_current
