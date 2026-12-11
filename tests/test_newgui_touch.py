"""Touch everything in the new window (newgui_4): on a small project whose overlaps and adjustment really run, every
row of every tab is selected, every button of every card and of the right-hand column pressed, every dialog opened
and answered (closed), every kind of the observations' table shown and its rows selected. Only that no error box
comes up is checked — not how anything looks. Widen it whenever a screen changes."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_registration_run import PARAMS, _project  # noqa: E402
from support import read_project_json


pytestmark = pytest.mark.rendering


@pytest.fixture(scope="module")
def walls_with_inputs(tmp_path_factory):
    from cloudet.register.position_edits import edit_position, move_scans
    from cloudet.data.settings import CloudetSettings, save_settings
    from cloudet.register.overlaps import compute_edges
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
    from cloudet.register.results import adjust_project

    root = _project(tmp_path_factory.mktemp("touch"))
    params = replace(PARAMS, use_photogrammetry=False)
    s0 = CloudetSettings()  # the walls are sparse (0.24 points/mm²): R3's pick of a face takes a wider round
    save_settings(root, CloudetSettings(registration=params, detection=replace(s0.detection, local_radius_mm=30.0)))
    pid = edit_position(root, None, "位置 1")
    move_scans(root, pid, ["a"])
    compute_edges(root, params)
    save_markers(root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0), position_id=pid),
                                  Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("a", "S001", (2100.0, -400.0, 1100.0), kind="sticker",
                                              use=False)], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint("ZBOXL11", (1.0, 2.0, 3.0)),
                                        PhotoPoint("ZBOXL12", (5.0, 2.0, 3.0)),
                                        PhotoPoint("ZBL1D11", (9.0, 2.0, 3.0))]))
    adjust_project(root, params)
    return root


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _settle(qtbot, window):
    from cloudet.gui.common.workers import Worker

    def finished():
        return (not window.job_queue.active and not any(worker.isRunning() for worker in window.findChildren(Worker))
                and window.register_panes.objects_tab.reads.worker is None and window.placed_view.reads.worker is None
                and window.register_panes.scans_tab.worker is None
                and not window.job_queue.sequence.busy)

    qtbot.waitUntil(finished, timeout=120_000)


def _touch_measure(qtbot, window):
    window.set_workspace("measure")
    _settle(qtbot, window)
    page = window.measure_page
    for item in _items(page.browser.tree):
        page.browser.tree.setCurrentItem(item)
    for button in (page.browser.new_object, page.next_pick.new_face, page.next_pick.mark_faces,
                   page.browser.move, page.faces.card.review, page.faces.card.assume):
        button.click()
        _settle(qtbot, window)
    page.browser.setCurrentIndex(1)
    page.settings.defaults.click()
    page.settings.apply.click()
    for name in ("measure_residuals", "measure_review", "measure_build", "measure_dimensions"):
        window.dockset.raise_(name)
    _settle(qtbot, window)
    window.set_workspace("register")
    _settle(qtbot, window)


def test_measure_review_can_visit_a_scan_after_editing_photo_use(qtbot, tmp_path):
    from cloudet.measure.survey_workflow import run_survey
    from register_testbed import open_window
    from survey_testbed import picked_project

    picked_project(tmp_path, with_photo=True)
    run_survey(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.browser.choose_face("front")
        review = page.faces.review
        qtbot.waitUntil(lambda: review.table.rowCount() > 2)
        page.faces.card.review.click()
        for index in range(review.table.rowCount()):
            review.table.selectRow(index)
        review.photo_button.click()
        _settle(qtbot, window)
        review.table.selectRow(review.table.rowCount() - 1)
        review.photo_button.click()
        _settle(qtbot, window)
        review.table.selectRow(0)
        review.scan_button.click()
        _settle(qtbot, window)


def _items(tree):
    out = []

    def walk(it):
        out.append(it)
        for k in range(it.childCount()):
            walk(it.child(k))
    for i in range(tree.topLevelItemCount()):
        walk(tree.topLevelItem(i))
    return out


PRESSED: list = []


def _press_card(qtbot, qapp, w, reselect):
    """Every button of the card, each after selecting the row again (a button may change the card); its use
    check box off and on."""
    for _twice in range(2):
        reselect()
        _settle(qtbot, w)
        cb = getattr(w.register_panes, "card_check", None)
        if cb is not None and cb.isEnabled():
            qtbot.waitUntil(lambda: w.register_panes.card_check is not None and w.register_panes.card_check.isVisibleTo(w))
            cb = w.register_panes.card_check
            PRESSED.append("card use")
            cb.setChecked(not cb.isChecked())
            _settle(qtbot, w)
    t = w.register_panes.card_table  # a table on the card (an overlap's faces): every row chosen
    for i in range(t.rowCount() if t.isVisibleTo(w) else 0):
        reselect()
        _settle(qtbot, w)
        if i < w.register_panes.card_table.rowCount():
            PRESSED.append("face row")
            _touch_review_face(qtbot, w, i)
    labels = list(getattr(w.register_panes, "card_button", {}))
    for label in labels:
        reselect()
        _settle(qtbot, w)
        b = w.register_panes.card_button.get(label)
        if b is not None and b.isEnabled():
            qtbot.waitUntil(lambda: (button := w.register_panes.card_button.get(label)) is not None and button.isVisibleTo(w))
            b = w.register_panes.card_button[label]
            PRESSED.append(label)
            b.click()
            _settle(qtbot, w)


def _touch_review_face(qtbot, window, row):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.register.overlap_faces import named_faces

    look = window.register_panes.scans_tab.look_result
    face = named_faces(look.found)[row]
    previous = len(window.errors)
    window.register_panes.card_table.selectRow(row)
    _settle(qtbot, window)
    if face.kind == "cylinder" and len(window.errors) > previous:
        # The synthetic walls can yield a cylinder candidate with no shared radial bins.
        message = "review: No cylinder bins have enough points from both scans. Check the face band."
        assert window.errors[previous:] == [message]
        window.errors.pop()
        for dialog in window.findChildren(QMessageBox):
            dialog.close()


def test_every_row_button_and_dialog_of_the_new_window_raises_no_error(qapp, walls_with_inputs, tmp_path,
                                                                     monkeypatch, qtbot):
    import re
    from types import SimpleNamespace

    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QTabBar, QToolTip

    from cloudet.gui.window import NewWindow
    from cloudet.data.settings import load_settings

    def unexpected_cursor(*_):
        pytest.fail("the new window requested a native override cursor")

    monkeypatch.setattr(QApplication, "setOverrideCursor", unexpected_cursor)
    monkeypatch.setattr(QApplication, "restoreOverrideCursor", unexpected_cursor)
    root = tmp_path / "p"
    shutil.copytree(walls_with_inputs, root)
    w = NewWindow(root)
    statuses = []
    w.statusBar().messageChanged.connect(statuses.append)
    w.show()  # use the dock tabs created by Qt on the offscreen platform
    w.raise_errors = False  # errors are collected (the box the user would see), not raised
    opened = []

    def answer(dlg):
        """Every dialog opened; the ones that make something to touch next accepted, the others closed."""
        opened.append(type(dlg).__name__)
        title = dlg.windowTitle()
        if title.startswith("Save"):
            if hasattr(dlg, "setTextValue"):
                dlg.setTextValue(f"s{len(opened)}")
            return QDialog.Accepted
        return QDialog.Rejected

    w.run_dialog = answer
    w.ask_open_file = lambda *a: ""
    w.ask_open_files = lambda *a: []
    _settle(qtbot, w)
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

    def press_summary(skip=()):
        for label, b in list(w.register_panes.summary.buttons.items()):
            if label not in skip and b.isEnabled() and b.isVisibleTo(w):
                PRESSED.append(label)
                b.click()
                _settle(qtbot, w)

    # make the things to touch: the objects, an adjustment saved
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    _settle(qtbot, w)
    names_button = w.register_panes.objects_tab.create_btn if w.register_panes.objects_tab.create_btn.isEnabled() else w.register_panes.objects_tab.set_rules_btn
    if names_button.isVisibleTo(w):
        names_button.click()
        dlg = w.name_rules.dialog
        from support import sample_name_rules

        dlg.example_button.click()
        dlg.fill(sample_name_rules())
        dlg.apply_button.click()
        _settle(qtbot, w)
    press_summary()  # Adjust, then Save … (accepted): a saved solution shown
    press_summary(skip=("Adjust",))  # Check, Compare on it

    for tab in (w.register_panes.objects_tab, w.register_panes.scans_tab, w.register_panes.solutions_tab):
        w.register_panes.tabs.setCurrentWidget(tab.page)
        _settle(qtbot, w)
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
            _settle(qtbot, w)
            if tab is w.register_panes.solutions_tab:
                text = w.register_panes.card.text()
                assert all(part not in text for part in ("uses:", "frame:", "left out:", "Cone shift"))
                assert all(part not in text for part in ("created:", "used by Measure"))
                assert "uses:" not in w.register_panes.summary.solution.toolTip()
            _press_card(qtbot, qapp, w, reselect)

    scans = w.register_panes.scans_tab
    w.register_panes.tabs.setCurrentWidget(scans.page)
    _settle(qtbot, w)
    # The overlap cards above exercise toggles in both directions. Explicitly
    # restore the fixture's connected network before testing its fixed frame.
    for exclusion in tuple(scans.exclusions):
        scans.include(exclusion.scans)
        _settle(qtbot, w)
    scans.compute_btn.click()
    _settle(qtbot, w)
    pid = w.project_state.view.scans.get("a").position_key
    for key in (("position", pid), ("stickers", pid), ("sticker", pid, "S001")):
        scans.tree.setCurrentItem(scans.nodes[key])
        _settle(qtbot, w)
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
    _settle(qtbot, w)
    assert "fixed frame" in scans.card.pose_label.text()
    w.register_panes.table.set_kind("cone")
    row = next(i for i in range(w.register_panes.table.table.rowCount()) if w.register_panes.table.table.item(i, 1).text() == "cone")
    assert w.register_panes.table.table.item(row, 2).text() == "a"
    assert w.register_panes.table.table.item(row, w.register_panes.table.POSITION).text() == "位置 1"
    w.register_panes.table.set_kind(None)
    scans.card.name_editor.setText("Position renamed on the card")
    scans.card.name_editor.editingFinished.emit()
    _settle(qtbot, w)
    assert scans.card.history.isVisibleTo(scans.position_card) and scans.card.pose_label.isVisibleTo(scans.position_card)
    assert "renamed from 位置 1 (by hand)" in scans.card.history.text()
    assert all(re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} · ", line) for line in scans.card.history.text().splitlines())
    assert "+00:00" not in scans.card.history.text() and "migration" not in scans.card.history.text()
    scans.nodes["position", pid].setText(0, "Position renamed in the tree")
    _settle(qtbot, w)
    assert w.project_state.view.scans.position_name(pid) == "Position renamed in the tree"
    for button in scans.position_card.findChildren(QPushButton):
        button.click()
        _settle(qtbot, w)
    w.set_workspace("mark")
    _settle(qtbot, w)
    host = w.mark_page
    mark = host.settings_panel
    scan_item = next(item for item in _items(host.groups_panel.tree)
                     if (key := item.data(0, Qt.UserRole)) and key[0] == "scan" and key[1] != host.state.open_scan)
    sid = scan_item.data(0, Qt.UserRole)[1]
    host.groups_panel.tree.itemDoubleClicked.emit(scan_item, 0)
    _settle(qtbot, w)
    assert host.state.open_scan == sid
    host.groups_panel.schedule_grid_build()
    _settle(qtbot, w)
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
    _settle(qtbot, w)
    assert w.project_state.view.settings.rules.suspect_p == 0.02
    assert "observation rows change their test mark" in w.statusBar().currentMessage()
    w.set_workspace("mark")
    mark.s_radius.setValue(mark.s_radius.value() + 1)
    wanted_radius = mark.s_radius.value()
    assert host.settings_panel.settings_dirty_label.text() == "1 changed, not applied"
    settings_path = root / "settings.json"
    before_mark = read_project_json(settings_path)
    mark.s_voxel.setValue(mark.s_voxel.value() + 0.1)
    host.settings_panel.apply_btn.click()
    _settle(qtbot, w)
    after_mark = read_project_json(settings_path)
    assert {k: v for k, v in after_mark.items() if k not in ("detection", "view")} == {
        k: v for k, v in before_mark.items() if k not in ("detection", "view")}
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
    qtbot.waitUntil(lambda: not host.outer.job_queue.sequence.busy, timeout=120_000)
    w.set_workspace("register")
    settings.restore_btn.click()
    settings.apply_btn.click()
    _settle(qtbot, w)
    assert w.project_state.view.settings.rules.suspect_p == 0.01
    w.rules_action.trigger()
    dialog = w.name_rules.dialog
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    _settle(qtbot, w)

    def name_face(dlg):
        if dlg.comboBoxItems():
            dlg.setTextValue(dlg.comboBoxItems()[0])
        else:
            dlg.setTextValue("Touch face")
        return QDialog.Accepted

    w.run_dialog = name_face
    face = w.register_panes.objects_tab.new_face()
    _settle(qtbot, w)
    assert any(p.child(i).text(0) == "Touch face"
               for p in dialog._object_items() for i in range(p.childCount()))
    w.register_panes.objects_tab.edit("move photo", ("ZBOXL11",), face)
    _settle(qtbot, w)
    assert any(dialog.preview_table.item(i, 1).text().endswith(" › Touch face")
               for i in range(dialog.preview_table.rowCount()))
    dialog.reject()
    w.run_dialog = answer

    t = w.register_panes.table
    for kind in [k for _label, k in t.FILTERS]:
        t.set_kind(kind)
        for b, _kinds in t.input_buttons.values():
            if b.isVisibleTo(w):
                b.click()
                _settle(qtbot, w)
        for i in range(t.table.rowCount()):
            t.table.selectRow(i)
        _settle(qtbot, w)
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
                PRESSED.append("use check")
                _settle(qtbot, w)

    # the Solutions tab's Measure radios (each row in turn, then back) and a name edited in its cell
    st = w.register_panes.solutions_tab
    w.register_panes.tabs.setCurrentWidget(st.page)
    _settle(qtbot, w)
    first = next(k for k, rb in st.radios.items() if rb.isChecked())
    for key in list(st.radios) + [first]:
        rb = st.radios.get(key)
        if rb is not None and not rb.isChecked():
            PRESSED.append("measure radio")
            rb.click()
            _settle(qtbot, w)
    key = next(iter(st.items))
    st.items[key].setText(1, "touched")
    PRESSED.append("name edit")
    _settle(qtbot, w)
    # the face Review's placement switch too
    if w.register_panes.face_review.look is not None:
        for b in w.register_panes.face_review.place.values():
            PRESSED.append("placement")
            b.click()
            _settle(qtbot, w)
    # every dock closed and opened again from the View menu, then Reset layout
    for act in [a for a in w.view_menu.actions() if a.isCheckable()]:
        for _twice in range(2):
            PRESSED.append("view menu")
            act.trigger()
            _settle(qtbot, w)
    PRESSED.append("reset layout")
    w.reset_layout_action.trigger()
    _settle(qtbot, w)
    press_summary(skip=("Adjust", "Check"))
    _touch_measure(qtbot, w)
    # Some patches on the sparse walls are recognized as cylinders before either scan has enough points.
    expected_refusals = {
        "review: No cylinder bins contain enough points for Review. Check the face band.",
        "review: No cylinder bins have enough points from both scans. Check the face band.",
    }
    assert set(w.errors) <= expected_refusals, w.errors
    w.errors.clear()
    # Recomputing the same overlaps leaves the saved calculation inputs current.
    w.register_panes.summary.buttons["Check"].click()
    _settle(qtbot, w)
    assert w.statusBar().currentMessage().startswith("checked (")
    w.close()
    assert not w.errors, w.errors
    for start in ("Pre-check: running", "Adjusting", "Checking the solution", "Computing the overlaps",
                  "Finding the points the ICP", "Reviewing face", "Applying Register settings",
                  "Applying Mark settings", "Opening "):
        assert any(message.startswith(start) for message in statuses), start
    assert any("spatial index" in message.lower() for message in statuses)
    for must in ("Pre-check", "Adjust", "Check", "Edit in table…", "face row", "use check", "card use", "measure radio",
                 "name edit", "view menu", "reset layout"):
        assert must in PRESSED, must
