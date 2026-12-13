"""Keep edited fields, displayed values, and saved settings distinct."""

from dataclasses import replace

from cloudet.data.settings import CloudetSettings
from cloudet.gui.common.settings_draft import SettingsDraft


def test_rounding_does_not_mark_form_dirty():
    """Rounded display values do not make the form dirty."""
    settings = CloudetSettings()
    settings.rules = replace(settings.rules, review_band_mm=3.04)
    shown = {"rules": {"review_band_mm": 3.0}}
    draft = SettingsDraft()
    draft.record(settings, shown)

    assert not draft.changes(shown)


def test_edit_merges_current_other_fields():
    """An edit uses other fields from the current settings."""
    before = CloudetSettings()
    current = replace(before, rules=replace(before.rules, review_band_mm=5.0))
    draft = SettingsDraft()
    draft.record(before, {"rules": {"review_band_mm": 3.0, "same_plane_deg": 10}})

    patch = draft.changes({"rules": {"review_band_mm": 3.0, "same_plane_deg": 12}})
    updated = patch.apply(current)

    assert updated.rules == replace(current.rules, same_plane_deg=12)
