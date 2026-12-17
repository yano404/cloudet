"""Route right-click commands to the indicated catalogue item."""

from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet
from cloudet.gui.register import object_scene_actions
from cloudet.gui.register.object_scene import ObjectTarget, ObjectTargetKind
from cloudet.gui.register.object_scene_actions import ObjectSceneActions


def open_context(monkeypatch, kind, identity, selected, *, read_only=False, browser=False):
    objects = Objects([Obj("housing", "Housing", faces=[
        Face("panel", "Panel", photo=("P1", "P2")),
        Face("rim", "Rim", photo=("P3",)),
    ])])
    photo = PhotoSet([PhotoPoint(f"P{number}", (float(number), 0., 0.)) for number in range(1, 4)])
    matches = MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P3", "S1", fixed=True)], 2.)
    guide = SimpleNamespace(key=("a", 0), plane_id=0, scan="a")
    selection = SimpleNamespace(photo_names=selected)
    window = SimpleNamespace(
        files=SimpleNamespace(read_only=read_only), workspace="register",
        project_state=SimpleNamespace(selection=selection), view3d=SimpleNamespace(plotter=None),
        guard=lambda command, **kwargs: command(), navigate=lambda *args: None,
        job_queue=SimpleNamespace(latest=lambda *args, **kwargs: None),
    )
    index = SimpleNamespace(data=lambda role: (kind.name.lower(), identity))
    tree = SimpleNamespace(indexAt=lambda position: index,
                           viewport=lambda: SimpleNamespace(mapToGlobal=lambda position: position))
    actions = ObjectSceneActions(SimpleNamespace(window=window, reads=SimpleNamespace(wanted=None), tree=tree))
    actions.load(SimpleNamespace(objects=objects, photo=photo, matches=matches, mark_links={guide.key: "rim"}))
    actions._outlines = (guide,)
    menus, calls = [], []
    monkeypatch.setattr(object_scene_actions, "action_menu", lambda parent, position, commands: menus.append(commands))
    monkeypatch.setattr(actions.edits, "move_photos", lambda browser, names: calls.append(("move", names)))
    monkeypatch.setattr(actions.edits, "new_face", lambda browser, names, title: calls.append(("new", names)))
    monkeypatch.setattr(actions.edits, "exclude_photo", lambda browser, names: calls.append(("exclude", names)))

    if browser:
        actions.browser_context(None)
    else:
        actions.context(ObjectTarget(kind, identity), None)
    assert selection.photo_names == selected
    commands, = menus
    return {title: run for title, run, *_ in commands}, calls


@pytest.mark.parametrize(("kind", "identity", "specific"), [
    (ObjectTargetKind.FACE, "rim", "Delete face"),
    (ObjectTargetKind.MARK, ("a", 0), "Unlink Mark plane"),
    (ObjectTargetKind.STICKER, "S1", None),
])
def test_scene_non_photo_context_uses_selection_only_for_move(monkeypatch, kind, identity, specific):
    commands, calls = open_context(monkeypatch, kind, identity, ("P2", "P1"))
    assert not any(label.startswith(("New face", "Don't use")) for label in commands)
    if specific is not None:
        assert commands[specific] is not None
    commands["Move points to…"]()
    assert calls == [("move", ("P1", "P2"))]


@pytest.mark.parametrize(("clicked", "names", "create", "exclude"), [
    ("P1", ("P1", "P2"), "New face from 2 points…", "Don't use these points"),
    ("P3", ("P3",), "New face from 1 point…", "Don't use this point"),
])
def test_scene_photo_context_targets_the_clicked_selection(monkeypatch, clicked, names, create, exclude):
    commands, calls = open_context(monkeypatch, ObjectTargetKind.PHOTO, clicked, ("P2", "P1"))
    for title in ("Move points to…", create, exclude):
        commands[title]()
    assert calls == [("move", names), ("new", names), ("exclude", names)]
    assert ("Unlink this pair…" in commands) == (clicked == "P3")


@pytest.mark.parametrize("browser", [False, True], ids=["scene", "browser"])
@pytest.mark.parametrize(("selected", "names"), [((), ("P3",)), (("P2", "P1"), ("P1", "P2"))])
def test_face_context_move_respects_selection_or_face_points(monkeypatch, browser, selected, names):
    commands, calls = open_context(monkeypatch, ObjectTargetKind.FACE, "rim", selected, browser=browser)
    commands["Move points to…"]()
    assert calls == [("move", names)]
    assert not any(label.startswith(("New face", "Don't use")) for label in commands)


def test_read_only_photo_context_leaves_edits_disabled(monkeypatch):
    commands, calls = open_context(monkeypatch, ObjectTargetKind.PHOTO, "P3", ("P1",), read_only=True)
    assert commands["New face from 1 point…"] is None
    assert commands["Don't use this point"] is None
    assert commands["Move points to…"] is None
    assert commands["Unlink this pair…"] is None
    assert not calls
