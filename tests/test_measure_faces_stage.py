"""Find scan regions from the Measure workspace."""

import pytest

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.object_storage import load_objects
from register_testbed import open_window
from survey_testbed import photogrammetry_search_project


pytestmark = pytest.mark.rendering


def test_finding_faces_shows_acquired_scans(tmp_path, qtbot):
    photogrammetry_search_project(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        qtbot.waitUntil(page.stages.find.isEnabled)
        page.stages.find.click()
        qtbot.waitUntil(lambda: not page.face_search.running)
        assert page.browser.items["face", "top"].text(1) == "✓ 2 scans"
        assert load_face_acquisition(tmp_path, "placed").faces["top"].scans == ("first", "second")
        assert not load_objects(tmp_path).face("top").sources


def test_missing_objects_opens_register_objects(tmp_path, qtbot):
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        window.measure_page.stages.open_objects.click()
        assert window.workspace == "register"
        assert window.register_panes.tabs.currentWidget() is window.register_panes.objects_tab.page


def test_a_return_opens_the_last_measure_stage(tmp_path, qtbot):
    from cloudet.gui.measure.stages import MeasureStage

    photogrammetry_search_project(tmp_path)
    with open_window(qtbot, tmp_path) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.stages.buttons[MeasureStage.INSPECT].click()
        window.set_workspace("register")
        window.set_workspace("measure")

        assert page.stages.buttons[MeasureStage.INSPECT].isChecked()
