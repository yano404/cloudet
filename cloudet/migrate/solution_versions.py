"""Convert the input fingerprints used before solutions recorded their observations."""

from itertools import chain
from zipfile import BadZipFile

from cloudet.data.calculation_values import calculation_input_version, calculation_payload_version
from cloudet.data.files import capture_reads, content_digest, read_bytes
from cloudet.data.formats import EDGES, SETTINGS, SOLUTION, validate_payload
from cloudet.data.input_versions import INPUTS, input_versions, record_input_fingerprint
from cloudet.data.overlap_files import overlap_attachment_versions, previous_overlap_name_counts, read_indexed_overlap
from cloudet.data.record_backups import converted_input_pairs
from cloudet.data.solutions import solution_owned_inputs
from cloudet.migrate.observation_versions import (
    converted_overlap_sources, migrate_observation_document, unverified_observation_version, verified_observation_version,
)
from cloudet.migrate.record_conversion import decode_conversion_record


def migrate_solution_document(root, document, *, preview=None):
    """Record value versions for the inputs shown in the Solutions pane."""
    body = document["body"]
    inputs = body.get("inputs")
    if "observation_versions" in body:
        converted = migrate_observation_document(root, document, SOLUTION, preview=preview)
        if not inputs:
            return converted
        current = converted or document
        return {**current, "body": {**current["body"], "inputs": {}}}
    if not inputs:
        return None
    if body.get("inputs_unknown"):
        return {**document, "body": {**body, "inputs": {}}}
    versions = {}
    owned = solution_owned_inputs(body)
    for kind, relative in INPUTS.items():
        if kind in owned or (kind == "photo_objects" and kind not in inputs):
            continue
        recorded = inputs.get(kind, {})
        if kind == "overlaps":
            versions.update(_overlap_versions(root, relative + "/index.json", recorded, preview))
        else:
            versions[relative] = _result_input_version(root, kind, relative, recorded, preview)
    return {**document, "body": {**body, "inputs": {}, "observation_versions": versions}}


def _result_input_version(root, kind, relative, recorded, preview):
    if recorded.get("path") is None:
        return None
    expected = recorded.get("sha256")
    if kind == "settings":
        version = _settings_version(root, relative, expected, preview)
    else:
        version = verified_observation_version(root, relative, expected, preview=preview)
    return version if version is not None else unverified_observation_version(expected)


def _settings_version(root, relative, expected, preview):
    try:
        path = root / relative
        planned = None if preview is None else preview.get(path.resolve())
        current = read_bytes(path) if planned is None else planned.converted
        version = calculation_input_version(root, relative, current)
        if record_input_fingerprint(current, "settings") == expected:
            return version
        if planned is not None and record_input_fingerprint(planned.original, "settings") == expected:
            return version
        for original, converted in converted_input_pairs(path, SETTINGS):
            if expected == record_input_fingerprint(original, "settings"):
                if calculation_input_version(root, relative, converted) == version:
                    return version
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _overlap_versions(root, relative, recorded, preview):
    if recorded.get("path") is None:
        return {relative: None}
    expected = recorded.get("sha256")
    path = root / relative
    try:
        planned = None if preview is None else preview.get(path.resolve())
        current = read_bytes(path) if planned is None else planned.converted
        original = (current,) if planned is None else (planned.original, current)
        copies = chain(original, converted_overlap_sources(path, current))
        for original in copies:
            if (content_digest(original) == expected or
                    input_versions(root, recorded={path.resolve(): original})["overlaps"].get("sha256") == expected):
                return _saved_overlap_inputs(root, path, current)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile):
        pass
    return {relative: unverified_observation_version(expected)}


def _saved_overlap_inputs(root, path, current):
    document, _ = decode_conversion_record(EDGES, current, path)
    index = validate_payload(path, EDGES, document["body"], units=document["units"], version=document["version"])
    attachments = overlap_attachment_versions(document)
    rows = index["pairs"]
    counts = previous_overlap_name_counts(rows)
    with capture_reads() as reads:
        for row in rows:
            if row["status"] == "ok":
                read_indexed_overlap(root, path.parent, row, counts, attachments)
    inputs = {source.relative_to(root).as_posix(): contents for source, contents in reads.items()}
    relative = path.relative_to(root).as_posix()
    return {relative: calculation_payload_version(relative, index),
            **{name: calculation_input_version(root, name, contents) for name, contents in inputs.items()}}
