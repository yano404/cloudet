"""Drive each workspace in the offscreen smoke scenario."""

from __future__ import annotations

import re
from types import SimpleNamespace

from PySide6.QtCore import QEvent, QModelIndex, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QMessageBox, QPushButton, QTabBar, QToolTip

from cloudet.data.settings import load_settings
from cloudet.gui.common.record_items import BRANCH_ROLE
from cloudet.gui.common.workers import Worker
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import FaceInputKey, ObjectKey
from cloudet.register.overlap_faces import named_faces
from tests.support.project_records import read_project_json, sample_name_rules
from tests.support.window_actions import choose_measure_stage, headers, table_rows, tree_command, tree_rows


def settle_window(qtbot, window):
    def finished():
        return (not window.job_queue.active and not any(worker.isRunning() for worker in window.findChildren(Worker))
                and window.register_panes.objects_tab.reads.worker is None and window.placed_view.reads.worker is None
                and window.register_panes.scans_tab.worker is None
                and not window.job_queue.sequence.busy)

    qtbot.waitUntil(finished, timeout=120_000)


def visit_measure(qtbot, window):
    window.set_workspace("measure")
    settle_window(qtbot, window)
    page = window.measure_page
    rows = tuple(tree_rows(page.browser.tree.model()))
    for index in rows:
        page.browser.tree.setCurrentIndex(index)
    photo_row = next((row for row in rows if isinstance(key := row.data(Qt.UserRole), FaceInputKey)
                      and key.source is None), None)
    if photo_row is not None:
        tree_command(page.browser.tree, photo_row, "Move points to…")
        settle_window(qtbot, window)
    for button in (page.browser.new_object, page.next_pick.new_face, page.add_mark_plane,
                   page.faces.card.review, page.faces.card.assume):
        button.click()
        settle_window(qtbot, window)
    for stage in MeasureStage:
        choose_measure_stage(page, stage)
    page.browser.setCurrentIndex(1)
    page.settings.defaults.click()
    page.settings.apply.click()
    for name in ("measure_residuals", "measure_review", "measure_construct", "measure_timeline"):
        window.dockset.raise_(name)
    settle_window(qtbot, window)
    window.set_workspace("register")
    settle_window(qtbot, window)


def _press_card(qtbot, window, reselect, pressed):
    """Every button of the card, each after selecting the row again (a button may change the card); its use
    check box off and on."""
    details = window.register_panes.scans_tab.overlap_card.details
    for _ in range(2):
        reselect()
        settle_window(qtbot, window)
        check = details.use
        if check.isVisibleTo(window) and check.isEnabled():
            pressed.append("card use")
            check.setChecked(not check.isChecked())
            settle_window(qtbot, window)
    table = details.table
    for row in range(table.model().rowCount() if table.isVisibleTo(window) else 0):
        reselect()
        settle_window(qtbot, window)
        if row < table.model().rowCount():
            pressed.append("face row")
            _touch_review_face(qtbot, window, row)
    labels = list(getattr(window.register_panes, "card_button", {}))
    for label in labels:
        reselect()
        settle_window(qtbot, window)
        card_button = window.register_panes.card_button.get(label)
        if card_button is not None and card_button.isEnabled():
            qtbot.waitUntil(lambda: (button := window.register_panes.card_button.get(label)) is not None
                            and button.isVisibleTo(window))
            card_button = window.register_panes.card_button[label]
            pressed.append(label)
            card_button.click()
            settle_window(qtbot, window)


def _touch_review_face(qtbot, window, row):
    look = window.register_panes.scans_tab.look_result
    face = named_faces(look.found)[row]
    previous = len(window.actions.errors)
    window.register_panes.scans_tab.overlap_card.details.table.selectRow(row)
    settle_window(qtbot, window)
    if face.kind == "cylinder" and len(window.actions.errors) > previous:
        # The synthetic walls can yield a cylinder candidate with no shared radial bins.
        message = "review: No cylinder bins have enough points from both scans. Check the face band."
        assert window.actions.errors[previous:] == [message]
        window.actions.errors.pop()
        for dialog in window.findChildren(QMessageBox):
            dialog.close()


def check_register_tabs(window, root, monkeypatch):
    assert not load_settings(root).name_rules.configured
    assert not window.register_panes.objects_tab.create_btn.isEnabled()
    assert window.register_panes.table.visible_observations
    browser_tabs = window.register_panes.tabs.tabBar()
    assert [browser_tabs.tabText(i) for i in range(browser_tabs.count())] == [
        "Objects", "Positions", "Solutions", "Settings"]
    assert not browser_tabs.styleSheet()
    titles = {"Review", "Observations", "Pre-check", "Compare"}
    assert {window.dockset.docks[key].windowTitle() for key in ("review", "observations", "precheck", "compare")} == titles
    tabs = [bar for bar in window.findChildren(QTabBar)
            if {bar.tabText(i) for i in range(bar.count())} == titles]
    assert tabs
    hints = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, tip, *_: hints.append(tip))
    for i in range(tabs[0].count()):
        point = tabs[0].tabRect(i).center()
        QApplication.sendEvent(tabs[0], QHelpEvent(QEvent.ToolTip, point, tabs[0].mapToGlobal(point)))
    assert any("Positions tab" in hint for hint in hints)
    assert any("Solutions tab" in hint for hint in hints)
    assert "test" not in window.register_panes.table.HEADERS


def create_objects_from_rules(qtbot, window):
    objects = window.register_panes.objects_tab
    window.register_panes.tabs.setCurrentWidget(objects.page)
    settle_window(qtbot, window)
    names_button = objects.create_btn if objects.create_btn.isEnabled() else objects.set_rules_btn
    if names_button.isVisibleTo(window):
        names_button.click()
        dialog = window.name_rules.dialog
        dialog.example_button.click()
        dialog.fill(sample_name_rules())
        dialog.apply_button.click()
        settle_window(qtbot, window)


def visit_register_rows(qtbot, window, pressed):
    visit_object_rows(qtbot, window, pressed)
    for tab in (window.register_panes.scans_tab, window.register_panes.solutions_tab):
        window.register_panes.tabs.setCurrentWidget(tab.page)
        settle_window(qtbot, window)
        tree = tab.tree
        def row_key(index):
            key = index.data(BRANCH_ROLE)
            return index.data(Qt.UserRole) if key is None else key

        keys = [row_key(index) for index in tree_rows(tree.model())]
        for key in keys:
            def reselect(key=key, tree=tree):
                hit = next((index for index in tree_rows(tree.model()) if row_key(index) == key), QModelIndex())
                tree.setCurrentIndex(QModelIndex())
                if hit.isValid():
                    tree.setCurrentIndex(hit)
            reselect()
            settle_window(qtbot, window)
            if tab is window.register_panes.solutions_tab:
                text = window.register_panes.card.text()
                assert all(part not in text for part in ("uses:", "frame:", "left out:", "Cone shift"))
                assert all(part not in text for part in ("created:", "used by Measure"))
                assert "uses:" not in window.register_panes.summary.solution.toolTip()
            _press_card(qtbot, window, reselect, pressed)


def visit_object_rows(qtbot, window, pressed):
    objects = window.register_panes.objects_tab
    window.register_panes.tabs.setCurrentWidget(objects.page)
    settle_window(qtbot, window)
    keys = [key for row in tree_rows(objects.proxy) if (key := row.data(Qt.UserRole)) is not None]
    for key in keys:
        def reselect(key=key):
            objects.tree.setCurrentIndex(QModelIndex())
            objects.tree.setCurrentIndex(objects.register_index(key))

        reselect()
        settle_window(qtbot, window)
        _press_card(qtbot, window, reselect, pressed)


def check_position_card(qtbot, window):
    scans = window.register_panes.scans_tab
    window.register_panes.tabs.setCurrentWidget(scans.page)
    settle_window(qtbot, window)
    # The overlap cards above exercise toggles in both directions. Explicitly
    # restore the fixture's connected network before testing its fixed frame.
    for exclusion in tuple(scans.exclusions):
        scans.include(exclusion.scans)
        settle_window(qtbot, window)
    scans.compute_btn.click()
    settle_window(qtbot, window)
    pid = window.project_state.view.scans.get("a").position_key
    for key in (("position", pid), ("stickers", pid), ("sticker", pid, "S001")):
        scans.tree.setCurrentIndex(scans.nodes[key])
        settle_window(qtbot, window)
        assert "fixed frame" in scans.card.pose_label.text()
        assert not scans.move_button.isEnabled()
        assert window.register_panes.table.position_filter == pid
        if window.view3d.plotter is not None:
            content = window.placed_view.content
            point = next(point for point in content.points if point.symbol == "circle")
            assert point.size == (7 if key[0] == "sticker" else None)
            if key[0] == "position":
                assert any(point.symbol == "cross" for point in content.points)
            glyph, outline, label = window.view3d.scene.actors_for("point", point.key)
            assert glyph.GetPositionCoordinate().GetValue() == tuple(point.position)
            assert label.GetInput() == "S001" and all(label.GetDisplayOffset())
            assert label.GetTextProperty().GetColor() == (0., 0., 0.)
            assert label.GetTextProperty().GetBackgroundColor() == (1., 1., 1.)
            assert label.GetTextProperty().GetBackgroundOpacity() > 0
            assert glyph.GetMapper().GetInput().GetNumberOfPolys() == 0
            assert outline.GetProperty().GetColor() == (1., 1., 1.)
    if window.view3d.plotter is not None:
        scans.membership.pairs["S001"] = SimpleNamespace(photo="ZBOXL11")
        scans.card.show(scans.membership, pid, sticker="S001")
        point = next(point for point in window.placed_view.content.points if point.symbol == "filled_circle")
        glyph, _, _ = window.view3d.scene.actors_for("point", point.key)
        assert glyph.GetMapper().GetInput().GetNumberOfPolys() == 1
        scans.membership.pairs.pop("S001")
    cone = next(key for key in scans.nodes if key[:2] == ("cone", pid))
    scans.tree.setCurrentIndex(scans.nodes[cone])
    settle_window(qtbot, window)
    assert "fixed frame" in scans.card.pose_label.text()
    window.register_panes.table.set_kind("cone")
    columns = headers(window.register_panes.table.table)
    row = next(row for row in table_rows(window.register_panes.table.table) if row[1] == "cone")
    assert row[2] == "a"
    assert row[columns.index("position")] == "位置 1"
    window.register_panes.table.set_kind(None)
    scans.card.name_editor.setText("Position renamed on the card")
    scans.card.name_editor.editingFinished.emit()
    settle_window(qtbot, window)
    assert scans.card.history.isVisibleTo(scans.position_card) and scans.card.pose_label.isVisibleTo(scans.position_card)
    assert "renamed from 位置 1 (by hand)" in scans.card.history.text()
    assert all(re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} · ", line) for line in scans.card.history.text().splitlines())
    assert "+00:00" not in scans.card.history.text() and "migration" not in scans.card.history.text()
    name = scans.nodes["position", pid]
    name.model().setData(name, "Position renamed in the tree")
    settle_window(qtbot, window)
    assert window.project_state.view.scans.position_name(pid) == "Position renamed in the tree"
    for button in scans.position_card.findChildren(QPushButton):
        button.click()
        settle_window(qtbot, window)


def apply_workspace_settings(qtbot, window, root):
    window.set_workspace("mark")
    settle_window(qtbot, window)
    host = window.mark_page
    mark = host.settings_panel
    scan_index = next(index for index in tree_rows(host.browser.tree.model())
                      if (key := index.data(Qt.UserRole)) and key[0] == "scan" and key[1] != host.state.open_scan)
    sid = scan_index.data(Qt.UserRole)[1]
    host.browser.tree.doubleClicked.emit(scan_index)
    settle_window(qtbot, window)
    assert host.state.open_scan == sid
    host.browser.cloud.schedule_grid_build()
    settle_window(qtbot, window)
    help_text = host.settings_panel.settings_help_label.text()
    assert "Hover a setting for what it controls." in help_text and mark.s_radius.toolTip()
    for event in (QEvent.Enter, QEvent.FocusIn, QEvent.Leave, QEvent.FocusOut):
        QApplication.sendEvent(mark.s_radius, QEvent(event))
        assert host.settings_panel.settings_help_label.text() == help_text
    window.set_workspace("register")
    window.register_panes.tabs.setCurrentWidget(window.register_panes.register_settings.page)
    settings = window.register_panes.register_settings
    settings.editors["v", "suspect_p"].setValue(0.02)
    settings.apply_btn.click()
    settle_window(qtbot, window)
    assert window.project_state.view.settings.rules.suspect_p == 0.02
    assert "observation rows change their test mark" in window.statusBar().currentMessage()
    window.set_workspace("mark")
    mark.s_radius.setValue(mark.s_radius.value() + 1)
    wanted_radius = mark.s_radius.value()
    assert host.settings_panel.settings_dirty_label.text() == "1 changed, not applied"
    settings_path = root / "settings.json"
    before_mark = read_project_json(settings_path)
    host.settings_panel.apply_btn.click()
    settle_window(qtbot, window)
    after_mark = read_project_json(settings_path)
    assert {k: v for k, v in after_mark.items() if k != "detection"} == {
        k: v for k, v in before_mark.items() if k != "detection"}
    assert load_settings(root).detection.local_radius_mm == wanted_radius
    assert load_settings(root).rules.suspect_p == 0.02
    assert load_settings(root).name_rules.configured
    mark.sticker_centre_warning.setValue(0.45)
    assert load_settings(root).markers.centre_warning_mm == 0.3
    host.settings_panel.apply_btn.click()
    assert load_settings(root).markers.centre_warning_mm == 0.45
    assert "Markers updates the warnings" in window.statusBar().currentMessage()
    mark.restore_btn.click()
    assert load_settings(root).markers.centre_warning_mm == 0.45
    assert load_settings(root).detection.local_radius_mm == wanted_radius
    host.settings_panel.apply_btn.click()
    assert load_settings(root).detection.local_radius_mm == mark.s_radius.value()
    assert load_settings(root).markers.centre_warning_mm == 0.3
    assert load_settings(root).rules.suspect_p == 0.02
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy, timeout=120_000)
    window.set_workspace("register")
    settings.restore_btn.click()
    settings.apply_btn.click()
    settle_window(qtbot, window)
    assert window.project_state.view.settings.rules.suspect_p == 0.01


def check_open_name_rules(qtbot, window, answer):
    window.rules_action.trigger()
    dialog = window.name_rules.dialog
    window.register_panes.tabs.setCurrentWidget(window.register_panes.objects_tab.page)
    settle_window(qtbot, window)

    def name_face(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue("Touch face")
        return QDialog.Accepted

    window.dialogs.run = name_face
    objects = window.register_panes.objects_tab
    owner = next(row for row in tree_rows(objects.proxy)
                 if isinstance(key := row.data(Qt.UserRole), ObjectKey) and key.identity is not None)
    objects.tree.setCurrentIndex(owner)
    window.register_panes.card_button["New face here…"].click()
    settle_window(qtbot, window)
    assert any(row.data() == "Touch face" for row in tree_rows(dialog.tree.model()))
    catalogue = window.project_state.view.catalogue.objects
    face = next(face for _, face in catalogue.faces() if face.name == "Touch face")
    objects.actions.edit("move photo", ("ZBOXL11",), face.id)
    settle_window(qtbot, window)
    assert any(row[1].endswith(" › Touch face") for row in table_rows(dialog.preview_table))
    dialog.reject()
    window.dialogs.run = answer


def visit_observations(qtbot, window, pressed):
    t = window.register_panes.table
    for kind in [k for _label, k in t.FILTERS]:
        t.set_kind(kind)
        for b, _kinds in t.input_buttons.values():
            if b.isVisibleTo(window):
                b.click()
                settle_window(qtbot, window)
        model = t.table.model()
        for row in range(model.rowCount()):
            t.table.selectRow(row)
        settle_window(qtbot, window)
        # the use check of every row that can be switched: off and on again (the table is filled again after each)
        keys = [r.key for r in t.visible_observations if r.switchable]
        for key in keys:
            for _twice in range(2):
                indexes = (model.index(row, 0) for row in range(model.rowCount()))
                index = next((index for index in indexes if t.table.record_at(index).key == key), None)
                if index is None:
                    break
                state = Qt.Unchecked if index.data(Qt.CheckStateRole) == Qt.Checked else Qt.Checked
                model.setData(index, state, Qt.CheckStateRole)
                pressed.append("use check")
                settle_window(qtbot, window)


def switch_solution_and_docks(qtbot, window, pressed):
    # the Solutions tab's Measure radios (each row in turn, then back) and a name edited in its cell
    st = window.register_panes.solutions_tab
    window.register_panes.tabs.setCurrentWidget(st.page)
    settle_window(qtbot, window)
    first = next(k for k, rb in st.radios.items() if rb.isChecked())
    for key in list(st.radios) + [first]:
        rb = st.radios.get(key)
        if rb is not None and not rb.isChecked():
            pressed.append("measure radio")
            rb.click()
            settle_window(qtbot, window)
    name = st.solution_index(st.solution_ids[0], 1)
    name.model().setData(name, "touched")
    pressed.append("name edit")
    settle_window(qtbot, window)
    # the face Review's placement switch too
    if window.register_panes.face_review.look is not None:
        for b in window.register_panes.face_review.place.values():
            pressed.append("placement")
            b.click()
            settle_window(qtbot, window)
    # every dock closed and opened again from the View menu, then Reset layout
    for act in [a for a in window.view_controls.menu.actions() if a.isCheckable() and a.isEnabled()]:
        for _twice in range(2):
            pressed.append("view menu")
            act.trigger()
            settle_window(qtbot, window)
    pressed.append("reset layout")
    window.view_controls.reset_action.trigger()
    settle_window(qtbot, window)
