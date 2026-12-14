"""Save settings from two windows without replacing another window’s changes."""

from __future__ import annotations

from dataclasses import replace

from cloudet.migrate.project_formats import migrate_project
from tests.support.project_records import write_project_record


def _new_window_saves_its_row(root):
    from cloudet.data.settings import load_settings, save_settings

    s = load_settings(root)
    save_settings(root, replace(s, registration=replace(s.registration, use_edges=False, hold_photogrammetry=True,
                                                        reference="b")))


def test_form_saves_only_its_sections(tmp_path):
    """The settings form saves only its sections."""
    from cloudet.data.settings import CloudetSettings, load_settings, save_settings, save_settings_changes

    save_settings(tmp_path, CloudetSettings())
    before = load_settings(tmp_path)
    mine = replace(before, detection=replace(before.detection, local_radius_mm=7.0),
                   features=replace(before.features, height_mm=1.234))
    _new_window_saves_its_row(tmp_path)

    save_settings_changes(tmp_path, before, mine, sections=("detection", "features"))
    got = load_settings(tmp_path)
    assert got.detection.local_radius_mm == 7.0 and got.features.height_mm == 1.234
    assert got.registration.use_edges is False


def test_split_hold_keeps_other_value(tmp_path):
    """Saving one hold value keeps the value inherited from the shared switch."""
    project = tmp_path
    from cloudet.data.formats import SETTINGS
    from cloudet.data.settings import load_settings, save_settings_changes

    write_project_record(project / "settings.json", SETTINGS, {"registration": {"hold_sticker_sigma": True}})
    migrate_project(project)
    before = load_settings(project)
    after = replace(before, registration=replace(before.registration, hold_sticker_normal=False))

    save_settings_changes(project, before, after, sections=("registration",))

    assert load_settings(project).registration == after.registration


def test_review_save_keeps_measure_distance(tmp_path):
    """Saving the review distance keeps the inherited measure distance."""
    project = tmp_path
    from cloudet.data.formats import SETTINGS
    from cloudet.data.settings import load_settings, save_settings_changes

    write_project_record(project / "settings.json", SETTINGS, {"rules": {"same_plane_mm": 4.0}})
    migrate_project(project)
    before = load_settings(project)
    after = replace(before, rules=replace(before.rules, same_plane_mm=5.0))

    save_settings_changes(project, before, after, sections=("rules",))

    assert load_settings(project).rules == after.rules
