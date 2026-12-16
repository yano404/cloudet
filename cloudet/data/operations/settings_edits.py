"""Merge settings changes and record their operation in the same save."""

from dataclasses import asdict, fields, replace
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.settings import (
    CloudetSettings, read_settings_document, save_settings, save_settings_document, settings_from_document,
    with_registration_changes,
)


_SECTIONS = ("detection", "features", "registration", "markers", "name_rules", "rules")


def save_settings_changes(project_dir: str | Path, before: CloudetSettings, after: CloudetSettings,
                          warn=print, *, sections=None, workspace="register") -> CloudetSettings:
    """Record only requested changes, preserving settings saved by another editor."""
    with project_writer(project_dir):
        path = Path(project_dir) / "settings.json"
        try:
            document = read_settings_document(path)
        except FileNotFoundError:
            current = CloudetSettings()
            document = {"version": 1, "units": "mm"}
        else:
            current = settings_from_document(document, warn=warn)
        if sections is None:
            document = None
        values, edits = {}, {}
        for section in _SECTIONS:
            saved = getattr(current, section)
            changed = (_section_changes(section, getattr(before, section), getattr(after, section), saved)
                       if sections is None or section in sections else {})
            if not changed:
                values[section] = saved
                continue
            values[section] = (with_registration_changes(saved, changed) if section == "registration"
                               else replace(saved, **changed))
            serialized = asdict(values[section])
            if document is not None:
                _write_section(document, section, changed, serialized)
            edits[section] = {name: serialized[name] for name in changed}
        if not edits:
            return current
        merged = CloudetSettings(**values)
        action = record_operation(f"{workspace}.settings.apply", values={"settings": edits})
        with publish_project_actions(project_dir, (action,), (path,)) as provenance:
            if document is None:
                save_settings(project_dir, merged, inputs=(provenance,))
            else:
                save_settings_document(path, document, inputs=(provenance,))
        return merged


def _section_changes(section, baseline, requested, saved):
    changed = {setting.name: value for setting in fields(requested)
               if (value := getattr(requested, setting.name)) != getattr(baseline, setting.name)
               and value != getattr(saved, setting.name)}
    for name in changed:
        if getattr(saved, name) != getattr(baseline, name):
            raise ValueError(f"Settings changed while editing {section}.{name}. Read them again before saving.")
    return changed


def _write_section(document, section, changed, serialized):
    stored = document.setdefault(section, {})
    keys = set(changed)
    if section == "rules" and "same_plane_mm" in keys and "pick_same_face_mm" not in stored:
        keys.add("pick_same_face_mm")
    stored.update({key: serialized[key] for key in serialized if key in keys})
