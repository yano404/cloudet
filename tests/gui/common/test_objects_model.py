"""Check the shared catalogue's Qt model without opening a window."""

from PySide6.QtCore import QPersistentModelIndex
from PySide6.QtTest import QAbstractItemModelTester

from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.gui.common.objects_model import ObjectsModel
from cloudet.gui.project_selection import FaceKey, ObjectKey
from cloudet.gui.project_state import ProjectState


def test_rename_keeps_the_row(qapp):
    """Renaming a face keeps its index valid in every attached view."""
    state = ProjectState()
    catalogue = ObjectsModel(state, lambda _scan: "#000000")
    state.publish_objects(Objects(unassigned=[Face("top", "Top")]))
    row = QPersistentModelIndex(catalogue.source_index(FaceKey("top")))

    state.publish_objects(Objects(unassigned=[Face("top", "Cap")]))

    assert row.isValid() and row.data() == "Cap"


def test_move_keeps_the_face_identity(qapp):
    """Moving a face changes its parent without removing its model index."""
    state = ProjectState()
    catalogue = ObjectsModel(state, lambda _scan: "#000000")
    QAbstractItemModelTester(catalogue, QAbstractItemModelTester.FailureReportingMode.Warning, catalogue)
    face = Face("top", "Top")
    state.publish_objects(Objects([Obj("box", "Box")], unassigned=[face]))
    row = QPersistentModelIndex(catalogue.source_index(FaceKey("top")))

    state.publish_objects(Objects([Obj("box", "Box", faces=[face])]))

    assert row.parent() == catalogue.source_index(ObjectKey("box"))
