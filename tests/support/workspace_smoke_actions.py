"""Drive each workspace in the offscreen smoke scenario."""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, Qt

from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import FaceInputKey, ObjectKey
from tests.support.window_actions import choose_measure_stage, tree_command, tree_rows


def settle_window(qtbot, window):
    from cloudet.gui.common.workers import Worker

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
    for name in ("measure_residuals", "measure_review", "measure_build"):
        window.dockset.raise_(name)
    settle_window(qtbot, window)
    window.set_workspace("register")
    settle_window(qtbot, window)


def _items(tree):
    out = []

    def walk(it):
        out.append(it)
        for k in range(it.childCount()):
            walk(it.child(k))
    for i in range(tree.topLevelItemCount()):
        walk(tree.topLevelItem(i))
    return out


def _press_card(qtbot, w, reselect, pressed):
    """Every button of the card, each after selecting the row again (a button may change the card); its use
    check box off and on."""
    for _twice in range(2):
        reselect()
        settle_window(qtbot, w)
        cb = getattr(w.register_panes, "card_check", None)
        if cb is not None and cb.isEnabled():
            qtbot.waitUntil(lambda: w.register_panes.card_check is not None and w.register_panes.card_check.isVisibleTo(w))
            cb = w.register_panes.card_check
            pressed.append("card use")
            cb.setChecked(not cb.isChecked())
            settle_window(qtbot, w)
    t = w.register_panes.card_table  # a table on the card (an overlap's faces): every row chosen
    for i in range(t.rowCount() if t.isVisibleTo(w) else 0):
        reselect()
        settle_window(qtbot, w)
        if i < w.register_panes.card_table.rowCount():
            pressed.append("face row")
            _touch_review_face(qtbot, w, i)
    labels = list(getattr(w.register_panes, "card_button", {}))
    for label in labels:
        reselect()
        settle_window(qtbot, w)
        b = w.register_panes.card_button.get(label)
        if b is not None and b.isEnabled():
            qtbot.waitUntil(lambda: (button := w.register_panes.card_button.get(label)) is not None and button.isVisibleTo(w))
            b = w.register_panes.card_button[label]
            pressed.append(label)
            b.click()
            settle_window(qtbot, w)


def _touch_review_face(qtbot, window, row):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.register.overlap_faces import named_faces

    look = window.register_panes.scans_tab.look_result
    face = named_faces(look.found)[row]
    previous = len(window.actions.errors)
    window.register_panes.card_table.selectRow(row)
    settle_window(qtbot, window)
    if face.kind == "cylinder" and len(window.actions.errors) > previous:
        # The synthetic walls can yield a cylinder candidate with no shared radial bins.
        message = "review: No cylinder bins have enough points from both scans. Check the face band."
        assert window.actions.errors[previous:] == [message]
        window.actions.errors.pop()
        for dialog in window.findChildren(QMessageBox):
            dialog.close()


def check_register_tabs(w, root, monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QTabBar, QToolTip
    from cloudet.data.settings import load_settings

    assert not load_settings(root).name_rules.configured
    assert not w.register_panes.objects_tab.create_btn.isEnabled()
    assert w.register_panes.table.rows
    browser_tabs = w.register_panes.tabs.tabBar()
    assert [browser_tabs.tabText(i) for i in range(browser_tabs.count())] == [
        "Objects", "Positions", "Solutions", "Settings"]
    assert not browser_tabs.styleSheet()
    titles = {"Review", "Observations", "Pre-check", "Compare"}
    assert {w.dockset.docks[key].windowTitle() for key in ("review", "observations", "precheck", "compare")} == titles
    tabs = [bar for bar in w.findChildren(QTabBar)
            if {bar.tabText(i) for i in range(bar.count())} == titles]
    assert tabs
    hints = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, tip, *_: hints.append(tip))
    for i in range(tabs[0].count()):
        point = tabs[0].tabRect(i).center()
        QApplication.sendEvent(tabs[0], QHelpEvent(QEvent.ToolTip, point, tabs[0].mapToGlobal(point)))
    assert any("Positions tab" in hint for hint in hints)
    assert any("Solutions tab" in hint for hint in hints)
    assert "test" not in w.register_panes.table.HEADERS


def create_objects_from_rules(qtbot, w):
    # make the things to touch: the objects, an adjustment saved
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    settle_window(qtbot, w)
    names_button = w.register_panes.objects_tab.create_btn if w.register_panes.objects_tab.create_btn.isEnabled() else w.register_panes.objects_tab.set_rules_btn
    if names_button.isVisibleTo(w):
        names_button.click()
        dlg = w.name_rules.dialog
        from tests.support.project_records import sample_name_rules

        dlg.example_button.click()
        dlg.fill(sample_name_rules())
        dlg.apply_button.click()
        settle_window(qtbot, w)


def visit_register_rows(qtbot, w, pressed):
    visit_object_rows(qtbot, w, pressed)
    for tab in (w.register_panes.scans_tab, w.register_panes.solutions_tab):
        w.register_panes.tabs.setCurrentWidget(tab.page)
        settle_window(qtbot, w)
        tree = tab.tree
        keys = []
        for it in _items(tree):
            d = it.data(0, Qt.UserRole)
            keys.append(tuple(d) if isinstance(d, (list, tuple)) else d)
        for key in keys:
            def reselect(key=key, tree=tree):
                hit = next((it for it in _items(tree) if (tuple(it.data(0, Qt.UserRole))
                            if isinstance(it.data(0, Qt.UserRole), (list, tuple)) else it.data(0, Qt.UserRole)) == key),
                           None)
                tree.setCurrentItem(None)
                if hit is not None:
                    tree.setCurrentItem(hit)
            reselect()
            settle_window(qtbot, w)
            if tab is w.register_panes.solutions_tab:
                text = w.register_panes.card.text()
                assert all(part not in text for part in ("uses:", "frame:", "left out:", "Cone shift"))
                assert all(part not in text for part in ("created:", "used by Measure"))
                assert "uses:" not in w.register_panes.summary.solution.toolTip()
            _press_card(qtbot, w, reselect, pressed)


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


def check_position_card(qtbot, w):
    import re
    from types import SimpleNamespace
    from PySide6.QtWidgets import QPushButton

    scans = w.register_panes.scans_tab
    w.register_panes.tabs.setCurrentWidget(scans.page)
    settle_window(qtbot, w)
    # The overlap cards above exercise toggles in both directions. Explicitly
    # restore the fixture's connected network before testing its fixed frame.
    for exclusion in tuple(scans.exclusions):
        scans.include(exclusion.scans)
        settle_window(qtbot, w)
    scans.compute_btn.click()
    settle_window(qtbot, w)
    pid = w.project_state.view.scans.get("a").position_key
    for key in (("position", pid), ("stickers", pid), ("sticker", pid, "S001")):
        scans.tree.setCurrentItem(scans.nodes[key])
        settle_window(qtbot, w)
        assert "fixed frame" in scans.card.pose_label.text()
        assert not scans.move_button.isEnabled()
        assert w.register_panes.table.position_filter == pid
        if w.view3d.plotter is not None:
            content = w.placed_view.content
            point = next(point for point in content.points if point.symbol == "circle")
            assert point.size == (7 if key[0] == "sticker" else None)
            if key[0] == "position":
                assert any(point.symbol == "cross" for point in content.points)
            glyph, outline, label = w.view3d.scene.actors_for("point", point.key)
            assert glyph.GetPositionCoordinate().GetValue() == tuple(point.position)
            assert label.GetInput() == "S001" and all(label.GetDisplayOffset())
            assert label.GetTextProperty().GetColor() == (0., 0., 0.)
            assert label.GetTextProperty().GetBackgroundColor() == (1., 1., 1.)
            assert label.GetTextProperty().GetBackgroundOpacity() > 0
            assert glyph.GetMapper().GetInput().GetNumberOfPolys() == 0
            assert outline.GetProperty().GetColor() == (1., 1., 1.)
    if w.view3d.plotter is not None:
        scans.membership.pairs["S001"] = SimpleNamespace(photo="ZBOXL11")
        scans.card.show(scans.membership, pid, sticker="S001")
        point = next(point for point in w.placed_view.content.points if point.symbol == "filled_circle")
        glyph, _, _ = w.view3d.scene.actors_for("point", point.key)
        assert glyph.GetMapper().GetInput().GetNumberOfPolys() == 1
        scans.membership.pairs.pop("S001")
    cone = next(key for key in scans.nodes if key[:2] == ("cone", pid))
    scans.tree.setCurrentItem(scans.nodes[cone])
    settle_window(qtbot, w)
    assert "fixed frame" in scans.card.pose_label.text()
    w.register_panes.table.set_kind("cone")
    row = next(i for i in range(w.register_panes.table.table.rowCount()) if w.register_panes.table.table.item(i, 1).text() == "cone")
    assert w.register_panes.table.table.item(row, 2).text() == "a"
    assert w.register_panes.table.table.item(row, w.register_panes.table.POSITION).text() == "位置 1"
    w.register_panes.table.set_kind(None)
    scans.card.name_editor.setText("Position renamed on the card")
    scans.card.name_editor.editingFinished.emit()
    settle_window(qtbot, w)
    assert scans.card.history.isVisibleTo(scans.position_card) and scans.card.pose_label.isVisibleTo(scans.position_card)
    assert "renamed from 位置 1 (by hand)" in scans.card.history.text()
    assert all(re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} · ", line) for line in scans.card.history.text().splitlines())
    assert "+00:00" not in scans.card.history.text() and "migration" not in scans.card.history.text()
    scans.nodes["position", pid].setText(0, "Position renamed in the tree")
    settle_window(qtbot, w)
    assert w.project_state.view.scans.position_name(pid) == "Position renamed in the tree"
    for button in scans.position_card.findChildren(QPushButton):
        button.click()
        settle_window(qtbot, w)


def apply_workspace_settings(qtbot, w, root):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtWidgets import QApplication
    from cloudet.data.settings import load_settings
    from tests.support.project_records import read_project_json

    w.set_workspace("mark")
    settle_window(qtbot, w)
    host = w.mark_page
    mark = host.settings_panel
    scan_item = next(item for item in _items(host.browser.tree)
                     if (key := item.data(0, Qt.UserRole)) and key[0] == "scan" and key[1] != host.state.open_scan)
    sid = scan_item.data(0, Qt.UserRole)[1]
    host.browser.tree.itemDoubleClicked.emit(scan_item, 0)
    settle_window(qtbot, w)
    assert host.state.open_scan == sid
    host.browser.cloud.schedule_grid_build()
    settle_window(qtbot, w)
    help_text = host.settings_panel.settings_help_label.text()
    assert "Hover a setting for what it controls." in help_text and mark.s_radius.toolTip()
    for event in (QEvent.Enter, QEvent.FocusIn, QEvent.Leave, QEvent.FocusOut):
        QApplication.sendEvent(mark.s_radius, QEvent(event))
        assert host.settings_panel.settings_help_label.text() == help_text
    w.set_workspace("register")
    w.register_panes.tabs.setCurrentWidget(w.register_panes.register_settings.page)
    settings = w.register_panes.register_settings
    settings.editors["v", "suspect_p"].setValue(0.02)
    settings.apply_btn.click()
    settle_window(qtbot, w)
    assert w.project_state.view.settings.rules.suspect_p == 0.02
    assert "observation rows change their test mark" in w.statusBar().currentMessage()
    w.set_workspace("mark")
    mark.s_radius.setValue(mark.s_radius.value() + 1)
    wanted_radius = mark.s_radius.value()
    assert host.settings_panel.settings_dirty_label.text() == "1 changed, not applied"
    settings_path = root / "settings.json"
    before_mark = read_project_json(settings_path)
    host.settings_panel.apply_btn.click()
    settle_window(qtbot, w)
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
    assert "Markers updates the warnings" in w.statusBar().currentMessage()
    mark.restore_btn.click()
    assert load_settings(root).markers.centre_warning_mm == 0.45
    assert load_settings(root).detection.local_radius_mm == wanted_radius
    host.settings_panel.apply_btn.click()
    assert load_settings(root).detection.local_radius_mm == mark.s_radius.value()
    assert load_settings(root).markers.centre_warning_mm == 0.3
    assert load_settings(root).rules.suspect_p == 0.02
    qtbot.waitUntil(lambda: not host.window().job_queue.sequence.busy, timeout=120_000)
    w.set_workspace("register")
    settings.restore_btn.click()
    settings.apply_btn.click()
    settle_window(qtbot, w)
    assert w.project_state.view.settings.rules.suspect_p == 0.01


def check_open_name_rules(qtbot, w, answer):
    from PySide6.QtWidgets import QDialog, QInputDialog

    w.rules_action.trigger()
    dialog = w.name_rules.dialog
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    settle_window(qtbot, w)

    def name_face(dlg):
        if isinstance(dlg, QInputDialog):
            dlg.setTextValue("Touch face")
        return QDialog.Accepted

    w.dialogs.run = name_face
    objects = w.register_panes.objects_tab
    owner = next(row for row in tree_rows(objects.proxy)
                 if isinstance(key := row.data(Qt.UserRole), ObjectKey) and key.identity is not None)
    objects.tree.setCurrentIndex(owner)
    w.register_panes.card_button["New face here…"].click()
    settle_window(qtbot, w)
    assert any(p.child(i).text(0) == "Touch face"
               for p in (dialog.tree.topLevelItem(row) for row in range(dialog.tree.topLevelItemCount()))
               for i in range(p.childCount()))
    objects.actions.edit("move photo", ("ZBOXL11",), "Touch_face")
    settle_window(qtbot, w)
    assert any(dialog.preview_table.item(i, 1).text().endswith(" › Touch face")
               for i in range(dialog.preview_table.rowCount()))
    dialog.reject()
    w.dialogs.run = answer


def visit_observations(qtbot, w, pressed):
    from PySide6.QtCore import Qt

    t = w.register_panes.table
    for kind in [k for _label, k in t.FILTERS]:
        t.set_kind(kind)
        for b, _kinds in t.input_buttons.values():
            if b.isVisibleTo(w):
                b.click()
                settle_window(qtbot, w)
        for i in range(t.table.rowCount()):
            t.table.selectRow(i)
        settle_window(qtbot, w)
        # the use check of every row that can be switched: off and on again (the table is filled again after each)
        keys = [r.key for r in t.rows if r.switchable]
        for key in keys:
            for _twice in range(2):
                row = next((i for i in range(t.table.rowCount())
                            if t.table.item(i, 0).data(Qt.UserRole + 1) == key), None)
                if row is None:
                    break
                it = t.table.item(row, 0)
                it.setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked)
                pressed.append("use check")
                settle_window(qtbot, w)


def switch_solution_and_docks(qtbot, w, pressed):
    # the Solutions tab's Measure radios (each row in turn, then back) and a name edited in its cell
    st = w.register_panes.solutions_tab
    w.register_panes.tabs.setCurrentWidget(st.page)
    settle_window(qtbot, w)
    first = next(k for k, rb in st.radios.items() if rb.isChecked())
    for key in list(st.radios) + [first]:
        rb = st.radios.get(key)
        if rb is not None and not rb.isChecked():
            pressed.append("measure radio")
            rb.click()
            settle_window(qtbot, w)
    key = next(iter(st.items))
    st.items[key].setText(1, "touched")
    pressed.append("name edit")
    settle_window(qtbot, w)
    # the face Review's placement switch too
    if w.register_panes.face_review.look is not None:
        for b in w.register_panes.face_review.place.values():
            pressed.append("placement")
            b.click()
            settle_window(qtbot, w)
    # every dock closed and opened again from the View menu, then Reset layout
    for act in [a for a in w.view_controls.menu.actions() if a.isCheckable() and a.isEnabled()]:
        for _twice in range(2):
            pressed.append("view menu")
            act.trigger()
            settle_window(qtbot, w)
    pressed.append("reset layout")
    w.view_controls.reset_action.trigger()
    settle_window(qtbot, w)
