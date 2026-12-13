"""Save settings from two windows without replacing another window’s changes."""

from __future__ import annotations

from dataclasses import replace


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


def test_ignores_removed_cylinder_fields():
    """Loading settings ignores removed cylinder controls."""
    from cloudet.data.settings import CloudetSettings, settings_from_document

    notices = []
    settings = settings_from_document(
        {"detection": {"cylinder_shell_half_width_mm": 2, "cylinder_axial_half_length_mm": 30}},
        warn=notices.append,
    )
    assert settings.detection == CloudetSettings().detection
    assert notices == []


def test_split_hold_keeps_other_value(tmp_path):
    """Saving one hold value keeps the value inherited from the shared switch."""
    from cloudet.data.formats import SETTINGS, store_payload
    from cloudet.data.settings import load_settings, save_settings_changes

    store_payload(tmp_path / "settings.json", SETTINGS, {"registration": {"hold_sticker_sigma": True}})
    before = load_settings(tmp_path)
    after = replace(before, registration=replace(before.registration, hold_sticker_normal=False))

    save_settings_changes(tmp_path, before, after, sections=("registration",))

    assert load_settings(tmp_path).registration == after.registration


def test_review_save_keeps_measure_distance(tmp_path):
    """Saving the review distance keeps the inherited measure distance."""
    from cloudet.data.formats import SETTINGS, store_payload
    from cloudet.data.settings import load_settings, save_settings_changes

    store_payload(tmp_path / "settings.json", SETTINGS, {"rules": {"same_plane_mm": 4.0}})
    before = load_settings(tmp_path)
    after = replace(before, rules=replace(before.rules, same_plane_mm=5.0))

    save_settings_changes(tmp_path, before, after, sections=("rules",))

    assert load_settings(tmp_path).rules == after.rules
