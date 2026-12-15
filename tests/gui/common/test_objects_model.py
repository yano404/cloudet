"""Check the shared catalogue's Qt model without opening a window."""

import pytest
from PySide6.QtCore import QPersistentModelIndex, Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtTest import QAbstractItemModelTester
from PySide6.QtWidgets import QTreeView, QWidget

from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.gui.common.catalogue_rows import CatalogueNote, RegisteredRow
from cloudet.gui.common.objects_model import CatalogueView, ObjectsModel, ObjectsProxy
from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.common.workspace_layout import TreeColumnWidths
from cloudet.gui.measure.browser import MeasureBrowser
from cloudet.gui.project_selection import FaceKey, ObjectKey, PhotoPointKey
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


@pytest.fixture
def browser(qtbot):
    state = ProjectState()
    catalogue = ObjectsModel(state, lambda _scan: "#000000")
    view = MeasureBrowser(QWidget(), catalogue, state, lambda _previous: None, MacPreferences())
    qtbot.addWidget(view)
    return state, catalogue, view


def test_deleted_choice_stays_empty(browser):
    """Qt's fallback row after deletion is never adopted as a project choice."""
    state, _, view = browser
    faces = [Face(f"face-{number}", f"Face {number}") for number in range(10)]
    state.publish_objects(Objects([Obj("box", "Box", faces=faces)]))
    view.choose_face("face-1")
    assert state.selection.current == FaceKey("face-1")

    state.publish_objects(Objects([Obj("box", "Box", faces=[face for face in faces if face.id != "face-1"])]))

    assert state.selection.current is None
    assert not view.tree.selectionModel().hasSelection()


def test_counts_sort_by_value(browser):
    """Counts in the found column are compared numerically."""
    state, catalogue, view = browser
    state.publish_objects(Objects([Obj("larger", "Larger"), Obj("smaller", "Smaller")]))
    for identity, count in (("larger", 10), ("smaller", 2)):
        catalogue.set_catalogue_note(ObjectKey(identity), CatalogueNote(f"{count} / {count}", sort_value=count))

    view.tree.sortByColumn(1, Qt.AscendingOrder)

    assert view.catalogue_index(ObjectKey("smaller")).row() < view.catalogue_index(ObjectKey("larger")).row()


def test_registration_evidence_is_filtered(browser):
    """Both views share the face while each shows its own evidence."""
    state, catalogue, view = browser
    owner, face, photo = ObjectKey("box"), FaceKey("top"), PhotoPointKey("P1")
    state.publish_objects(Objects([Obj("box", "Box", faces=[Face("top", "Top", photo=("P1",))])]))
    point = RegisteredRow(photo, photo, ("photo", "P1", None), CatalogueNote("P1"))
    panel = RegisteredRow(face, face, ("face", "top"), CatalogueNote(""), children=(point,))
    catalogue.show_registration((RegisteredRow(owner, owner, ("object", "box"), CatalogueNote(""), children=(panel,)),))
    registration = ObjectsProxy(catalogue, view, view=CatalogueView.REGISTER)

    fitted_face = view.catalogue_index(face)
    register_face = registration.mapFromSource(catalogue.registration_index(face))
    assert view.proxy.mapToSource(fitted_face) == registration.mapToSource(register_face)
    assert view.proxy.index(0, 0, fitted_face).data() == "photogrammetry · 1 points"
    assert registration.index(0, 0, register_face).data() == "P1"


def test_registration_sorts_photo_names(browser):
    """The name column compares the photos shown in Register."""
    state, catalogue, view = browser
    owner, face = ObjectKey("box"), FaceKey("top")
    state.publish_objects(Objects([Obj("box", "Box", faces=[Face("top", "Top", photo=("P1", "P2"))])]))
    photos = tuple(RegisteredRow(PhotoPointKey(name), PhotoPointKey(name), ("photo", name, None), CatalogueNote(name))
                   for name in ("P1", "P2"))
    panel = RegisteredRow(face, face, ("face", "top"), CatalogueNote(""), children=photos)
    catalogue.show_registration((RegisteredRow(owner, owner, ("object", "box"), CatalogueNote(""), children=(panel,)),))
    registration = ObjectsProxy(catalogue, view, view=CatalogueView.REGISTER)

    registration.sort(0, Qt.DescendingOrder)
    register_face = registration.mapFromSource(catalogue.registration_index(face))

    assert registration.index(0, 0, register_face).data() == "P2"


def test_registration_sorts_scan_counts(browser):
    """The flag column compares the measurement counts as numbers."""
    state, catalogue, view = browser
    owner = ObjectKey("box")
    counts = (("top", 10), ("side", 2))
    state.publish_objects(Objects([Obj("box", "Box", faces=[Face(name, name.title()) for name, _ in counts])]))
    panels = tuple(RegisteredRow(FaceKey(name), FaceKey(name), ("face", name), CatalogueNote(""),
                                 CatalogueNote(f"{count} scans", sort_value=count)) for name, count in counts)
    catalogue.show_registration((RegisteredRow(owner, owner, ("object", "box"), CatalogueNote(""), children=panels),))
    registration = ObjectsProxy(catalogue, view, view=CatalogueView.REGISTER)

    registration.sort(1, Qt.AscendingOrder)
    register_owner = registration.mapFromSource(catalogue.registration_index(owner))

    assert registration.index(0, 1, register_owner).data() == "2 scans"


def test_repeated_photo_has_two_rows(browser):
    """Repeated observations leave both visible rows addressable."""
    state, catalogue, view = browser
    owner, face, photo = ObjectKey("box"), FaceKey("top"), PhotoPointKey("P1")
    state.publish_objects(Objects([Obj("box", "Box", faces=[Face("top", "Top", photo=("P1", "P1"))])]))
    QAbstractItemModelTester(catalogue, QAbstractItemModelTester.FailureReportingMode.Warning, catalogue)
    point = RegisteredRow(photo, photo, ("photo", "P1", None), CatalogueNote("P1"))
    panel = RegisteredRow(face, face, ("face", "top"), CatalogueNote(""), children=(point, point))
    catalogue.show_registration((RegisteredRow(owner, owner, ("object", "box"), CatalogueNote(""), children=(panel,)),))
    registration = ObjectsProxy(catalogue, view, view=CatalogueView.REGISTER)
    register_face = registration.mapFromSource(catalogue.registration_index(face))
    first, second = (registration.index(row, 0, register_face) for row in range(2))

    assert first != second and first.data() == second.data() == "P1"


@pytest.fixture
def open_tree(qtbot):
    def create():
        preferences = MacPreferences()
        tree = QTreeView()
        qtbot.addWidget(tree)
        model = QStandardItemModel(0, 2, tree)
        model.setHorizontalHeaderLabels(["face", "value"])
        tree.setModel(model)
        tree.header().setStretchLastSection(False)
        widths = TreeColumnWidths(tree, preferences, "catalogue")
        widths.use_interactive_columns(lambda available: (available // 2, available // 2))
        return tree, widths, preferences

    return create


def test_default_is_not_saved(open_tree):
    _, _, preferences = open_tree()
    assert preferences.column_widths("catalogue") == ()


def test_reopening_preserves_manual_width(open_tree):
    tree, _, _ = open_tree()
    header = tree.header()
    chosen = header.sectionSize(0) + header.minimumSectionSize()
    header.resizeSection(0, chosen)

    reopened, _, _ = open_tree()
    assert reopened.header().sectionSize(0) == chosen


def test_reset_forgets_the_manual_width(open_tree):
    tree, widths, preferences = open_tree()
    header = tree.header()
    default = header.sectionSize(0)
    header.resizeSection(0, default + header.minimumSectionSize())

    widths.reset_column_widths()
    assert header.sectionSize(0) == default
    assert preferences.column_widths("catalogue") == ()
