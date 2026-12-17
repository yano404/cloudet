"""Present measurements and constructed geometry in separate branches."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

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


def test_uncertainty_heading_names_the_frame(with_width, qtbot):
    tree = with_width.tree
    header = tree.header()
    assert header.model().headerData(2, Qt.Horizontal) == "uncertainty"
    tree.scrollTo(with_width.catalogue_index(ConstructionKey("centre:housing:x:size")).siblingAtColumn(2))
    viewport = header.viewport()
    left = max(0, header.sectionViewportPosition(2))
    right = min(viewport.width(), header.sectionViewportPosition(2) + header.sectionSize(2))
    location = QPoint((left + right) // 2, viewport.height() // 2)
    assert header.logicalIndexAt(location) == 2
    help_label = _hover_tip(qtbot, viewport, location)
    bounds = QRect(viewport.mapToGlobal(QPoint(left, 0)), viewport.mapToGlobal(QPoint(right - 1, viewport.height())))
    assert help_label.text() == "1σ standard uncertainty in the survey frame"
    assert help_label.frameGeometry().adjusted(-1, -1, 1, 1).intersects(bounds)


def _hover_tip(qtbot, widget, position):
    window = widget.window()
    help_label = window.findChild(QLabel, "anchoredHelp")
    screen = window.screen().availableGeometry()
    pointer = widget.mapToGlobal(position)
    if not screen.contains(pointer):
        # The default offscreen desktop can be smaller than the test window.
        window.move(window.pos() + screen.center() - pointer)
        qtbot.waitUntil(lambda: screen.contains(widget.mapToGlobal(position)))
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    QTest.mouseMove(window.windowHandle(), QPoint(5, window.height() - 7))
    qtbot.waitUntil(lambda: not help_label.isVisible())
    QTest.mouseMove(window.windowHandle(), widget.mapTo(window, position))
    qtbot.waitUntil(help_label.isVisible)
    return help_label


def test_value_help_touches_its_cell(with_width, qtbot):
    tree = with_width.tree
    index = with_width.catalogue_index(ConstructionKey("centre:housing:x:size")).siblingAtColumn(2)
    tree.scrollTo(index.siblingAtColumn(3))
    viewport = tree.viewport()
    cell = tree.visualRect(index).intersected(viewport.rect())
    help_label = _hover_tip(qtbot, viewport, cell.center())
    bounds = QRect(viewport.mapToGlobal(cell.topLeft()), cell.size())
    assert help_label.text() == index.data(Qt.ToolTipRole)
    assert help_label.frameGeometry().adjusted(-1, -1, 1, 1).intersects(bounds)
    window = tree.window()
    export = index.siblingAtColumn(3)
    assert export.flags() & Qt.ItemIsEnabled and export.flags() & Qt.ItemIsUserCheckable
    assert export.data(Qt.CheckStateRole) in (Qt.Checked, Qt.Unchecked)
    next_cell = tree.visualRect(export).intersected(viewport.rect())
    assert not next_cell.isEmpty()
    export_bounds = QRect(viewport.mapToGlobal(next_cell.topLeft()), next_cell.size())
    assert not help_label.frameGeometry().intersects(export_bounds)
    QTest.mouseMove(window.windowHandle(), viewport.mapTo(window, next_cell.center()))
    qtbot.waitUntil(lambda: not help_label.isVisible())


def test_offset_hover_explains_the_operand(assembly, qtbot):
    window, _ = assembly
    actions = window.measure_page.assembly.actions
    button = actions.constructions["offset"]
    actions.scroll.ensureWidgetVisible(button)
    assert button.isVisible()
    assert button.isEnabled()
    help_label = _hover_tip(qtbot, button, button.rect().center())
    assert help_label.text() == "A plane parallel to a face, at a distance.\nChoose: Plane."
    assert help_label.frameGeometry().adjusted(-1, -1, 1, 1).intersects(_global_rect(button))
    assert not help_label.frameGeometry().intersects(_global_rect(actions.constructions["plane_from_plane_point"]))


def _global_rect(widget):
    return QRect(widget.mapToGlobal(QPoint()), widget.size())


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
