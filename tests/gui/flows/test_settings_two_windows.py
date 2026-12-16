"""Save settings from two windows without replacing another window’s changes."""

from __future__ import annotations

from dataclasses import replace

from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.settings import CloudetSettings, load_settings, save_settings


def _save_other_window(root):
    settings = load_settings(root)
    registration = replace(settings.registration, use_edges=False, hold_photogrammetry=True, reference="b")
    save_settings(root, replace(settings, registration=registration))


def test_form_saves_only_its_sections(tmp_path):
    """The settings form saves only its sections."""
    save_settings(tmp_path, CloudetSettings())
    before = load_settings(tmp_path)
    mine = replace(before, detection=replace(before.detection, local_radius_mm=7.0),
                   features=replace(before.features, height_mm=1.234))
    _save_other_window(tmp_path)

    save_settings_changes(tmp_path, before, mine, sections=("detection", "features"))
    got = load_settings(tmp_path)
    assert got.detection.local_radius_mm == 7.0 and got.features.height_mm == 1.234
    assert got.registration.use_edges is False


def test_split_hold_keeps_other_value(tmp_path):
    """Releasing the normal component leaves the tangent component fixed."""
    project = tmp_path
    settings = CloudetSettings()
    held = replace(settings.registration, hold_sticker_normal=True, hold_sticker_tangent=True)
    save_settings(project, replace(settings, registration=held))
    before = load_settings(project)
    after = replace(before, registration=replace(before.registration, hold_sticker_normal=False))

    save_settings_changes(project, before, after, sections=("registration",))

    saved = load_settings(project).registration
    assert saved == after.registration
    assert not saved.hold_sticker_normal and saved.hold_sticker_tangent


def test_review_save_keeps_measure_distance(tmp_path):
    """Saving the review distance keeps the measure distance."""
    project = tmp_path
    settings = CloudetSettings()
    rules = replace(settings.rules, same_plane_mm=4.0, pick_same_face_mm=4.0)
    save_settings(project, replace(settings, rules=rules))
    before = load_settings(project)
    after = replace(before, rules=replace(before.rules, same_plane_mm=5.0))

    save_settings_changes(project, before, after, sections=("rules",))

    saved = load_settings(project).rules
    assert saved == after.rules
    assert (saved.same_plane_mm, saved.pick_same_face_mm) == (5.0, 4.0)
