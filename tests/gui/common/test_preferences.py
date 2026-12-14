"""Keep machine preferences separate from stored project measurements."""

import numpy as np
import pytest
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QPushButton, QToolButton

from cloudet.data.settings import ViewSettings
from cloudet.gui.common.appearance import DEFAULT_DIFFERENCE_COLOURS, difference_colormap
from cloudet.gui.common.preferences import MacPreferences
from cloudet.gui.common.preferences_dialog import PreferencesDialog
from cloudet.gui.project_windows import ProjectWindows
from cloudet.gui.window import ProjectWindow
from cloudet.register.results import adjust_project

from tests.support.register_testbed import open_window, root  # noqa: F401


def test_welcome_opens_settings(qtbot):
    """Welcome opens settings without a project."""
    projects = ProjectWindows(ProjectWindow)
    projects.start(None)
    try:
        projects.current.settings_action.trigger()
        dialog, = [child for child in QApplication.topLevelWidgets() if isinstance(child, PreferencesDialog) and child.isVisible()]
        projects.current.settings_action.trigger()
        assert [child for child in QApplication.topLevelWidgets() if isinstance(child, PreferencesDialog) and child.isVisible()] == [dialog]
        assert projects.current.project_state.view.root is None
    finally:
        for dialog in QApplication.topLevelWidgets():
            if isinstance(dialog, PreferencesDialog):
                dialog.close()
        projects.current.close()


@pytest.fixture
def edited_preferences(qtbot):
    preferences = MacPreferences()
    dialog = PreferencesDialog(preferences, None)
    qtbot.addWidget(dialog)
    dialog.voxel_size.setValue(1.25)
    dialog.compute.setCurrentIndex(dialog.compute.findData("numpy"))

    return preferences


def test_edits_apply_to_the_open_window(edited_preferences):
    assert edited_preferences.view.display_voxel_size_mm == 1.25


def test_display_value_is_loaded_again(edited_preferences):
    assert MacPreferences().view.display_voxel_size_mm == 1.25


def test_compute_device_is_loaded_again(edited_preferences):
    assert MacPreferences().compute_backend == "numpy"


def test_page_selection_names_window(qtbot):
    dialog = PreferencesDialog(MacPreferences(), None)
    qtbot.addWidget(dialog)

    next(button for button in dialog.findChildren(QToolButton) if button.text() == "Performance").click()

    assert dialog.windowTitle() == "Performance"


def test_numbers_have_no_stepper(qtbot):
    dialog = PreferencesDialog(MacPreferences(), None)
    qtbot.addWidget(dialog)

    assert all(editor.buttonSymbols() == QAbstractSpinBox.NoButtons
               for editor in dialog.findChildren(QAbstractSpinBox))


def test_default_voxel_shows_one_decimal(qtbot):
    """Default voxel size uses one decimal place."""
    dialog = PreferencesDialog(MacPreferences(), None)
    qtbot.addWidget(dialog)
    assert dialog.voxel_size.text() == dialog.voxel_size.locale().toString(0.5, "f", 1)


def test_restore_affects_current_page_only(qtbot):
    """Restore defaults changes only its page."""
    preferences = MacPreferences()
    preferences.update(display_voxel_size_mm=2.0, compute_backend="numpy")
    dialog = PreferencesDialog(preferences, None)
    qtbot.addWidget(dialog)
    restore, = [button for button in dialog.pages.currentWidget().findChildren(QPushButton)
                if button.text() == "Restore defaults"]
    restore.click()

    assert preferences.view == ViewSettings()
    assert preferences.compute_backend == "numpy"


@pytest.fixture
def alternate_colours(qtbot):
    preferences = MacPreferences()
    dialog = PreferencesDialog(preferences, None)
    qtbot.addWidget(dialog)
    dialog.difference_colours.setCurrentText("RdBu")
    return dialog


def test_switch_updates_the_preview(alternate_colours):
    alternate_colours.show()
    strip = alternate_colours.difference_preview.grab().toImage()
    pixel = strip.pixelColor(0, strip.height() // 2)
    expected = difference_colormap("RdBu").map(0.0, mode="qcolor")
    assert max(abs(channel - reference) for channel, reference in zip(pixel.getRgb(), expected.getRgb())) <= 2


def test_colour_choice_is_loaded_again(alternate_colours):
    assert MacPreferences().difference_colours == "RdBu"


def test_restore_resets_difference_colours(alternate_colours):
    restore, = alternate_colours.pages.currentWidget().findChildren(QPushButton)
    restore.click()

    assert alternate_colours.difference_colours.currentText() == DEFAULT_DIFFERENCE_COLOURS


@pytest.mark.rendering
def test_display_edits_preserve_adjustment(qtbot, root):
    """Local display preferences leave adjustment unchanged."""
    path = root / "settings.json"
    settings_bytes = path.read_bytes()
    with open_window(qtbot, root) as window:
        registration = window.project_state.view.settings.registration
        original = adjust_project(root, registration, save=False).adjustment
        window.preferences.update(display_voxel_size_mm=1.5, overlay_max_points=20_000, difference_colours="RdBu")
        revised = adjust_project(root, window.project_state.view.settings.registration, save=False).adjustment

    assert path.read_bytes() == settings_bytes
    assert tuple(original.transforms) == tuple(revised.transforms)
    for scan in original.transforms:
        np.testing.assert_array_equal(original.transforms[scan], revised.transforms[scan])
    assert revised.classes == original.classes
