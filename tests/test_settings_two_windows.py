"""The current window's saves of settings.json put on it only what that window changed (newgui_3): the new
window's Use / Hold / Frame row saved meanwhile is kept."""

from __future__ import annotations

from dataclasses import replace

from test_registration_run import _Harness, project, qapp  # noqa: F401 - fixtures


def _new_window_saves_its_row(root):
    from cloudet.project.store import load_settings, save_settings

    s = load_settings(root)
    save_settings(root, replace(s, registration=replace(s.registration, use_edges=False, hold_photogrammetry=True,
                                                        reference="b")))


def test_the_registration_form_keeps_what_the_new_window_saved(qapp, project, tmp_path):  # noqa: F811
    import shutil

    from cloudet.project.store import load_settings

    root = tmp_path / "p"
    shutil.copytree(project[0], root)
    win = _Harness(root)
    panel = win.registration_panel
    panel._rg_write_form(win.settings.registration)
    _new_window_saves_its_row(root)  # this window has not read it
    panel.rg_inputs["voxel_mm"].setValue(5.0)  # the form commits as it changes
    panel._rg_save_params(panel._rg_params())
    got = load_settings(root).registration
    assert got.voxel_mm == 5.0
    assert got.use_edges is False and got.hold_photogrammetry is True and got.reference == "b"
    assert panel._rg_params() == got == win.settings.registration  # the file, the window and the form agree


def test_an_action_uses_what_the_file_says_after_the_new_window_saved(qapp, project, tmp_path):  # noqa: F811
    import shutil

    root = tmp_path / "p"
    shutil.copytree(project[0], root)
    win = _Harness(root)
    panel = win.registration_panel
    panel._rg_write_form(win.settings.registration)
    _new_window_saves_its_row(root)
    used = panel._rg_save_params(panel._rg_params())  # what Adjust / Compute / Match call first
    assert used.use_edges is False and used.reference == "b" and panel._rg_params() == used


def test_the_settings_form_saves_only_its_sections(tmp_path):
    from cloudet.project.store import CloudetSettings, load_settings, save_settings, save_settings_sections

    save_settings(tmp_path, CloudetSettings())
    mine = load_settings(tmp_path)  # the current window's settings in memory
    _new_window_saves_its_row(tmp_path)
    mine.detection = replace(mine.detection, local_radius_mm=7.0)
    mine.features = replace(mine.features, height_mm=1.234)  # Feature's height, saved by Save as Default too
    from cloudet.project.store import SETTINGS_SECTIONS

    save_settings_sections(tmp_path, mine, [s for s in SETTINGS_SECTIONS if s != "registration"])
    got = load_settings(tmp_path)
    assert got.detection.local_radius_mm == 7.0 and got.features.height_mm == 1.234
    assert got.registration.use_edges is False
