"""The old window's saves of settings.json put on it only what that window changed (newgui_3): the new
window's Use / Hold / Frame row saved meanwhile is kept."""

from __future__ import annotations

from dataclasses import replace


def _new_window_saves_its_row(root):
    from cloudet.data.store import load_settings, save_settings

    s = load_settings(root)
    save_settings(root, replace(s, registration=replace(s.registration, use_edges=False, hold_photogrammetry=True,
                                                        reference="b")))


def test_the_settings_form_saves_only_its_sections(tmp_path):
    from cloudet.data.store import CloudetSettings, load_settings, save_settings, save_settings_sections

    save_settings(tmp_path, CloudetSettings())
    mine = load_settings(tmp_path)  # the old window's settings in memory
    _new_window_saves_its_row(tmp_path)
    mine.detection = replace(mine.detection, local_radius_mm=7.0)
    mine.features = replace(mine.features, height_mm=1.234)  # Feature's height, saved by Save as Default too
    from cloudet.data.store import SETTINGS_SECTIONS

    save_settings_sections(tmp_path, mine, [s for s in SETTINGS_SECTIONS if s != "registration"])
    got = load_settings(tmp_path)
    assert got.detection.local_radius_mm == 7.0 and got.features.height_mm == 1.234
    assert got.registration.use_edges is False


def test_loading_settings_ignores_removed_cylinder_controls():
    from cloudet.data.settings import CloudetSettings, settings_from_document

    notices = []
    settings = settings_from_document(
        {"detection": {"cylinder_shell_half_width_mm": 2, "cylinder_axial_half_length_mm": 30}},
        warn=notices.append,
    )
    assert settings.detection == CloudetSettings().detection
    assert notices == []


def test_saving_one_hold_value_keeps_the_value_inherited_from_the_shared_switch(tmp_path):
    from cloudet.data.formats import SETTINGS, store_payload
    from cloudet.data.settings import load_settings, save_settings_changes

    store_payload(tmp_path / "settings.json", SETTINGS, {"registration": {"hold_sticker_sigma": True}})
    before = load_settings(tmp_path)
    after = replace(before, registration=replace(before.registration, hold_sticker_normal=False))

    save_settings_changes(tmp_path, before, after, sections=("registration",))

    assert load_settings(tmp_path).registration == after.registration


def test_saving_the_review_distance_keeps_the_inherited_measure_distance(tmp_path):
    from cloudet.data.formats import SETTINGS, store_payload
    from cloudet.data.settings import load_settings, save_settings_changes

    store_payload(tmp_path / "settings.json", SETTINGS, {"rules": {"same_plane_mm": 4.0}})
    before = load_settings(tmp_path)
    after = replace(before, rules=replace(before.rules, same_plane_mm=5.0))

    save_settings_changes(tmp_path, before, after, sections=("rules",))

    assert load_settings(tmp_path).rules == after.rules
