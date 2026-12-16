"""Edit the photogrammetry exclusion settings through Register."""

from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QListWidget

from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.settings import load_settings, save_settings
from tests.support.photo_testbed import make_photo_window, open_inputs, qapp, window  # noqa: F401


@pytest.mark.rendering
def test_settings_save_chosen_object_id(open_inputs, monkeypatch):
    """Register settings save the selected object id."""
    objects = Objects([Obj("fixture", "Fixture", faces=[Face("side", "Side", photo=("P1",))])])
    window = open_inputs(lambda project: save_objects(project, objects))
    project = window.project_state.view.root
    settings = window.register_panes.register_settings
    settings.form.load(load_settings(project))

    def choose(dialog):
        assert dialog.windowTitle() == "Photogrammetry points left out of Adjust"
        row = dialog.findChild(QListWidget).item(0)
        assert row.text() == "Fixture"
        row.setCheckState(Qt.Checked)
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", choose)
    exclusions = settings.photo_exclusions
    exclusions.add.click()
    assert exclusions.table.model().index(0, 0).data() == "Fixture"
    assert exclusions.table.model().index(0, 1).data() == "1"
    assert load_settings(project).registration.photogrammetry_exclude == ()
    settings.apply_btn.click()

    assert load_settings(project).registration.photogrammetry_exclude == ("fixture",)


@pytest.mark.rendering
def test_empty_choices_are_hidden(open_inputs, monkeypatch):
    """Photo exclusion choices omit objects without points."""

    objects = Objects([Obj("fixture", "Fixture", faces=[Face("side", "Side", photo=("P1",))]), Obj("blank", "Blank")])
    window = open_inputs(lambda project: save_objects(project, objects))
    seen = []

    def inspect(dialog):
        choices = dialog.findChild(QListWidget)
        seen.extend(choices.item(index).text() for index in range(choices.count()))
        return QDialog.Rejected

    monkeypatch.setattr(window.dialogs, "run", inspect)
    tabs = window.register_panes.tabs
    settings_index = next(index for index in range(tabs.count()) if tabs.tabText(index) == "Settings")
    tabs.setCurrentIndex(settings_index)
    window.register_panes.register_settings.photo_exclusions.add.click()
    assert seen == ["Fixture"]


@pytest.mark.rendering
def test_removed_exclusion_waits_for_apply(window):
    """Removing an excluded object remains a draft until apply."""
    project = window.project_state.view.root
    saved = load_settings(project)
    save_settings(project, replace(saved, registration=replace(saved.registration, photogrammetry_exclude=("fixture",))))
    settings = window.register_panes.register_settings
    settings.form.load(load_settings(project))

    exclusions = settings.photo_exclusions
    exclusions.table.selectRow(0)
    exclusions.remove.click()

    assert "None left out" in exclusions.table.model().index(0, 0).data()
    assert load_settings(project).registration.photogrammetry_exclude == ("fixture",)
    settings.apply_btn.click()
    assert load_settings(project).registration.photogrammetry_exclude == ()
