"""Present measurements and constructed geometry in separate branches."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QApplication, QToolTip, QTreeView

from cloudet.gui.measure.build_catalogue import BuildSection, centre_notices
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.gui.project_selection import ConstructionKey
from tests.gui.measure.test_measure_build_view import assembly


pytestmark = pytest.mark.rendering


@pytest.fixture
def with_width(assembly, qtbot):
    window, _ = assembly
    page = window.measure_page
    page.assembly.actions.commands["centre"].click()
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.FACE, "left"))
    page.assembly.actions.apply_button.click()
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)
    return page.browser


def test_width_is_listed_under_dimensions(with_width):
    dimension = with_width.catalogue_index(ConstructionKey("centre:housing:x:size"))
    assert dimension.parent() == with_width.catalogue_index(BuildSection.DIMENSIONS)


def _geometry_names(page):
    return [mark.label for mark in page.viewport.placed.content.points
            if isinstance(mark.key, tuple) and mark.key[0] in ("quantity", "width value") and mark.label]


def test_no_label_without_a_selection(assembly, with_width):
    window, _ = assembly
    page = window.measure_page

    page.viewport.escape()

    assert _geometry_names(page) == []


@pytest.mark.parametrize("view", ("browser", "scene"))
def test_scene_names_the_selected_item(assembly, with_width, qtbot, view):
    window, _ = assembly
    page = window.measure_page
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, "centre:housing:x:centre"))
    width = "centre:housing:x:size"
    if view == "browser":
        index = with_width.catalogue_index(ConstructionKey(width))
        tree = with_width.tree
        tree.scrollTo(index)
        qtbot.mouseClick(tree.viewport(), Qt.LeftButton, pos=tree.visualRect(index).center())
    else:
        page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, width))

    assert len(_geometry_names(page)) == 1
    assert _geometry_names(page)[0].startswith("Housing width x · 30.000 mm")


def test_uncertainty_matches_scene_label(assembly, with_width):
    window, _ = assembly
    page = window.measure_page
    width = "centre:housing:x:size"
    page.viewport.choose_scene_item(SceneItem(SceneItemKind.QUANTITY, width))

    uncertainty = with_width.catalogue_index(ConstructionKey(width)).siblingAtColumn(2).data()
    label, = _geometry_names(page)
    assert label.partition(" ± ")[2].removesuffix(" ✓") == uncertainty


def test_branch_name_has_a_tooltip(with_width):
    branch = with_width.catalogue_index(BuildSection.DIMENSIONS)
    assert branch.data(Qt.ToolTipRole) == "Dimensions"


def test_uncertainty_heading_names_the_frame(with_width, monkeypatch):
    shown = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, message, *_: shown.append(message))
    header = with_width.tree.header()
    standard_tree = QTreeView()
    standard_header = standard_tree.header()
    assert header.sectionsMovable() == standard_header.sectionsMovable()
    assert header.isFirstSectionMovable() == standard_header.isFirstSectionMovable()
    assert header.defaultAlignment() == standard_header.defaultAlignment()
    assert header.model().headerData(2, Qt.Horizontal) == "uncertainty"
    viewport = header.viewport()
    location = QPoint(header.sectionViewportPosition(2) + header.sectionSize(2) // 2, viewport.height() // 2)
    QApplication.sendEvent(viewport, QHelpEvent(QEvent.ToolTip, location, viewport.mapToGlobal(location)))
    assert shown == ["1σ standard uncertainty in the survey frame"]


def test_omits_a_centre_without_faces(with_width):
    branch = with_width.catalogue_index(BuildSection.CONSTRUCTION)
    tree = with_width.proxy
    names = [tree.index(row, 0, branch).data() for row in range(tree.rowCount(branch))]
    assert all("Housing centre y" not in name and "Housing centre z" not in name for name in names)


def test_explains_the_missing_centres(with_width):
    note = with_width.construction_note
    assert note.text().splitlines()[-1] == "Housing centre y, Housing centre z: no opposite faces"
    assert note.objectName() == "muted"


def test_failed_centre_is_a_warning(assembly, with_width):
    window, _ = assembly
    failure = "opposite face geometry unavailable"
    rows = [replace(row, warning=failure) if row.name == "Housing centre z" else row
            for row in window.measure_page.assembly.results.rows]
    missing, warnings = centre_notices(rows)

    with_width.show_constructions((), "Construction survey frame", warnings, centre_note=missing)

    assert with_width.construction_warning.text() == f"Housing centre z: {failure}"
    assert with_width.construction_warning.objectName() == "cautionNotice"

def test_recipe_controls_live_in_timeline(assembly):
    window, _ = assembly
    page = window.measure_page
    assert page.timeline.isAncestorOf(page.assembly.file_operations.recipe_controls)


def test_export_selection_keeps_undo(assembly, with_width, qtbot):
    window, _ = assembly
    undo = window.edit_history.action
    label = undo.text()
    assert undo.isEnabled()
    width = with_width.catalogue_index(ConstructionKey("centre:housing:x:size")).siblingAtColumn(3)

    assert with_width.proxy.setData(width, Qt.Unchecked, Qt.CheckStateRole)
    qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

    assert undo.text() == label
    assert undo.isEnabled()
