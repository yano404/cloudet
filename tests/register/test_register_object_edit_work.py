"""Catalogue edits use the Register work sequence without opening a rendered view."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data import cloud_identity
from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import prepare_cloud_identity
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.messages import WindowActions
from cloudet.gui.common.undo_stack import WindowUndo
from cloudet.gui.register.object_actions import ObjectActions
from cloudet.gui.register.object_scene_edits import ObjectSceneEdits
from cloudet.measure.face_guides import read_face_guides
from cloudet.register.object_tree import load_objects_browser
from cloudet.surfaces.mark_guides import MarkGuideChange
from tests.support.object_samples import named_photo_points, sample_objects
from tests.support.project_records import save_plane
from tests.support.survey_testbed import fixed_adjustment, photogrammetry_search_project


class _EditWindow:
    """Drive the product's edit collector with separate foreground and worker threads."""

    start_edit_work = WindowUndo.start_edit_work
    steps = WindowUndo.steps
    perform = WindowUndo.perform
    _collect_work = WindowUndo._collect_work
    _run_edit_part = WindowUndo._run_edit_part
    _resume_with = staticmethod(WindowUndo._resume_with)
    _observe = WindowUndo._observe
    _check_externals = WindowUndo._check_externals

    def __init__(self, root):
        self.window = self
        self.root = root.resolve()
        self.workspace = "register"
        view = SimpleNamespace(root=root, catalogue=SimpleNamespace(objects=load_objects(root)))
        self.project_state = SimpleNamespace(view=view)
        self.files = SimpleNamespace(require_editable=lambda: None)
        self.project = SimpleNamespace(exclusions=lambda _: (), mark=SimpleNamespace(record_plane_edit=lambda _before: None))
        self.edit_history = self
        self.versions = None
        self.restoring = False
        self.active_collection = None
        self.closed = False
        self.pending = None
        self.job = None
        self.messages = []
        self.published = []
        self.undo = []
        self.tab = SimpleNamespace(window=self, publish_object_edit=self.publish, reads=SimpleNamespace(wanted=None))
        self.actions = WindowActions(self, self.status, lambda: self.pending is not None)

    def run_steps(self, _name, steps, *, workspace):
        assert workspace == "register" and self.pending is None
        self.pending = self.steps(steps)
        self.job = next(self.pending)

    def _adopt_confirmed_edit(self, edit, label=None):
        if edit.changed_paths and self.root == edit.root:
            self.undo.append(edit)

    def status(self, message, *, workspace):
        assert workspace == "register"
        self.messages.append((current_thread(), message))

    status_now = status

    def publish(self, objects, *, completed=None):
        self.project_state.view.catalogue.objects = objects
        self.published.append((current_thread(), objects, completed))

    def finish(self, future):
        error = future.exception(timeout=10)
        with pytest.raises(StopIteration):
            if error is None:
                self.pending.send(future.result())
            else:
                self.pending.throw(error)
        self.pending = self.job = None


@pytest.fixture
def registered_clouds(tmp_path):
    points = np.zeros((200_000, 3))
    for number, scan in enumerate(("a", "b")):
        cloud = tmp_path / f"{scan}.ply"
        write_ply_xyz(cloud, points + number)
        os.utime(cloud, ns=(1_000_000_000, 1_000_000_000))
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply", fixed=True)]))
    fixed_adjustment(tmp_path, "placed", translations={"a": (0., 0., 0.), "b": (0., 0., 0.)})
    return tmp_path


def test_new_object_during_a_read_hashes_on_the_worker_and_records_one_undo(registered_clouds, monkeypatch):
    root = registered_clouds
    host = _EditWindow(root)
    tab = host.tab
    tab.reads.wanted = object()
    actions = ObjectActions(tab)
    hashing, resume = Event(), Event()
    hashes = []
    main = current_thread()
    digest = cloud_identity.file_digest
    clouds = {name: root / f"{name}.ply" for name in ("a", "b")}
    states = [path.stat() for path in clouds.values()]
    file_times = [max(state.st_mtime_ns, state.st_ctime_ns) for state in states]
    checked_at = min(file_times) + cloud_identity.RACY_NS - 1
    monkeypatch.setattr(cloud_identity, "time", SimpleNamespace(time_ns=lambda: checked_at))

    def track_hash(path, **options):
        if path.suffix == ".ply":
            hashes.append((path.name, current_thread()))
            hashing.set()
            assert resume.wait(5.)
        return digest(path, **options)

    def remember_clouds():
        for name, cloud in clouds.items():
            prepare_cloud_identity(cloud, memo_dir=scan_cache_dir(root, name)).remember()

    monkeypatch.setattr(cloud_identity, "file_digest", track_hash)
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert host.actions.run(lambda: host.perform(lambda: actions.edit("new object", None, "Cold")))
        future = executor.submit(host.job)
        try:
            assert hashing.wait(5.)
            assert not objects_path(root).exists() and not host.undo and not host.published
            assert not host.actions.run(lambda: actions.edit("new object", None, "Duplicate"))
            host.status("Foreground remained available", workspace="register")
        finally:
            resume.set()
        host.finish(future)

        assert [name for name, _ in hashes] == ["a.ply", "b.ply"]
        assert all(thread is not main for _, thread in hashes)
        assert len(host.undo) == 1 and len(host.published) == 1 and host.published[0][0] is main
        edit, = host.undo
        original = objects_path(root).read_bytes(), operation_history_path(root).read_bytes()
        history = read_operation_history(root).operations[-1]
        assert history.values["survey_inputs"][0]["placed_scans"] == ["a", "b"]
        edit.restore_records(undo=True)
        assert load_objects(root) is None
        edit.restore_records(undo=False)
        assert (objects_path(root).read_bytes(), operation_history_path(root).read_bytes()) == original
        host.project_state.view.catalogue.objects = load_objects(root)

        remember_clouds()
        assert all(cloud_identity.memoized_cloud_identity(cloud, memo_dir=scan_cache_dir(root, name)) is None
                   for name, cloud in clouds.items())
        hashes.clear()
        remember_clouds()
        assert [name for name, _ in hashes] == ["a.ply", "b.ply"]

        checked_at = max(file_times) + 2 * cloud_identity.RACY_NS
        remember_clouds()
        assert all(cloud_identity.memoized_cloud_identity(cloud, memo_dir=scan_cache_dir(root, name)) is not None
                   for name, cloud in clouds.items())
        hashes.clear()
        current, = load_objects(root).objects
        actions.edit("rename object", current.id, "Warm")
        host.finish(executor.submit(host.job))
    assert not hashes and len(host.undo) == 2
    assert load_objects(root).object(current.id).name == "Warm"
    assert all(thread is main for thread, _ in host.messages)


def test_register_split_and_restore_are_recorded_by_the_worker(tmp_path):
    points = named_photo_points()
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(name, tuple(xyz)) for name, xyz in points.items()]))
    initial = sample_objects(points)
    save_objects(tmp_path, initial)
    host = _EditWindow(tmp_path)
    actions = ObjectActions(host.tab)
    with ThreadPoolExecutor(max_workers=1) as executor:
        actions.edit("apply split", "BL1_D")
        assert load_objects(tmp_path).face("BL1_D").photo == initial.face("BL1_D").photo
        host.finish(executor.submit(host.job))
        split = load_objects(tmp_path)
        assert any((face.made or {}).get("of") == "BL1_D" for _, face in split.faces())
        actions.edit("undo split", "BL1_D")
        host.finish(executor.submit(host.job))
    assert load_objects(tmp_path).face("BL1_D").photo == initial.face("BL1_D").photo
    assert len(host.undo) == 2


def test_catalogue_repair_still_saves_with_an_unreadable_adjustment(registered_clouds):
    root = registered_clouds
    host = _EditWindow(root)
    actions = ObjectActions(host.tab)
    with ThreadPoolExecutor(max_workers=1) as executor:
        actions.edit("new object", None, "Before")
        host.finish(executor.submit(host.job))
        current, = load_objects(root).objects
        transforms = transforms_path(root)
        transforms.write_bytes(b"unreadable adjustment")
        actions.edit("rename object", current.id, "Repaired")
        host.finish(executor.submit(host.job))
    assert transforms.read_bytes() == b"unreadable adjustment"
    assert load_objects(root).object(current.id).name == "Repaired"
    assert "survey_inputs" not in read_operation_history(root).operations[-1].values
    assert len(host.undo) == 2


@pytest.mark.parametrize("ending", ["different project", "closed"])
def test_completed_save_does_not_publish_to_an_obsolete_window(registered_clouds, ending):
    root = registered_clouds
    host = _EditWindow(root)
    ObjectActions(host.tab).edit("new object", None, "Recorded")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(host.job)
        future.result(timeout=10)
        host.root = None if ending == "closed" else root / "other-project"
        host.closed = ending == "closed"
        host.project_state.view.root = host.root
        host.finish(future)
    assert load_objects(root).objects[0].name == "Recorded"
    assert not host.published and not host.undo


@pytest.fixture
def photo_catalogue(tmp_path):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.add_face(Face("receiver", "Receiver"), "fixture")
    save_objects(tmp_path, objects)
    return tmp_path


@pytest.mark.parametrize("action", ["exclude", "save"])
@pytest.mark.parametrize("condition", ["read-only", "stale project", "updating"])
def test_scene_edit_checks_editability_then_project_then_refresh(action, condition):
    notices = []

    def require_editable():
        if condition == "read-only":
            raise UserError("Read-only project")

    current, previous = object(), object()
    browser = SimpleNamespace(root=current if condition == "updating" else previous)
    window = SimpleNamespace(files=SimpleNamespace(require_editable=require_editable),
                             project_state=SimpleNamespace(view=SimpleNamespace(root=current)),
                             status=lambda message, **kwargs: notices.append((message, kwargs)))
    tab = SimpleNamespace(window=window, reads=SimpleNamespace(wanted=object()))
    edits = ObjectSceneEdits(tab, lambda: pytest.fail("Selection was cleared"))

    def invoke():
        if action == "exclude":
            edits.exclude_photo(browser, ["P1"])
        else:
            edits.save(browser, "Save face", lambda: pytest.fail("Edit was saved"), None)

    if condition == "read-only":
        with pytest.raises(UserError, match="Read-only project"):
            invoke()
    else:
        invoke()
    expected = [("Updating… try again in a moment.", {"workspace": "register"})] if condition == "updating" else []
    assert notices == expected


def test_scene_photo_exclusion_saves_and_notifies_after_writing(photo_catalogue):
    root = photo_catalogue
    host = _EditWindow(root)
    events = []

    def after_stickers_saved(message, **options):
        assert not load_photogrammetry(root).get("P1").use
        events.append((message, options))

    host.tab.after_stickers_saved = after_stickers_saved
    edits = ObjectSceneEdits(host.tab, lambda: pytest.fail("Selection was cleared"))
    edits.exclude_photo(load_objects_browser(root), ["P1"])

    assert events == [("1 point left out · Undo", {"include_precheck": True, "records": ("photo", "matches")})]
    assert load_photogrammetry(root).get("P2").use


def test_scene_clears_photos_only_after_a_successful_change(photo_catalogue):
    root = photo_catalogue
    host = _EditWindow(root)
    cleared = []
    edits = ObjectSceneEdits(host.tab, lambda: cleared.append(current_thread()))
    browser = load_objects_browser(root)
    selected = ["P1"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        host.tab.reads.wanted = object()
        edits.save_catalogue(browser, "Photogrammetry move", "move photo", selected, "receiver")
        assert host.job is None and not cleared
        assert "Updating" in host.messages[-1][1]
        host.tab.reads.wanted = None

        edits.save_catalogue(browser, "Photogrammetry move", "move photo", selected, "receiver")
        selected.append("P2")
        future = executor.submit(host.job)
        future.result(timeout=10)
        assert not cleared and not host.published
        host.finish(future)
        assert cleared == [current_thread()]
        assert load_objects(root).face("receiver").photo == ("P1",)

        edits.save_catalogue(load_objects_browser(root), "Face rename", "rename face", "receiver", "Receiver")
        host.finish(executor.submit(host.job))
        assert cleared == [current_thread()] and len(host.undo) == 1

        edits.save_catalogue(browser, "Photogrammetry move", "move photo", ["P2"], "receiver")
        before = objects_path(root).read_bytes(), operation_history_path(root).read_bytes()
        host.finish(executor.submit(host.job))
    assert "object scene changed" in host.messages[-1][1]
    assert len(host.undo) == 1 and cleared == [current_thread()]
    assert (objects_path(root).read_bytes(), operation_history_path(root).read_bytes()) == before


def test_mark_assignment_saves_with_the_same_scene_workflow(photo_catalogue):
    root = photo_catalogue
    points = read_ply_xyz(root / "first.ply")[:200]
    rows = np.arange(len(points))
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "inlier_source": rows}}
    save_plane(scan_dir(root, "first"), 1, "Mark", points, rows, None, None, fit_summary=fit)
    guide = next(entry for entry in read_face_guides(root).marks if entry.key == ("first", 1))
    host = _EditWindow(root)
    edits = ObjectSceneEdits(host.tab, lambda: pytest.fail("Mark assignment cleared photos"))
    edits._edit_mark(load_objects_browser(root), MarkGuideChange(guide, "receiver", True))
    assert not load_objects(root).face("receiver").sources
    with ThreadPoolExecutor(max_workers=1) as executor:
        host.finish(executor.submit(host.job))
    assert len(host.undo) == 1 and len(host.published) == 1
    mark, = load_objects(root).face("receiver").sources
    assert mark.mark_key == ("first", 1)
