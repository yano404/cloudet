"""Retain the freshness of a survey whose Build recipe values were preserved."""

from cloudet.data.files import content_digest, read_bytes
from cloudet.data.input_versions import measurement_input_version
from cloudet.data.osfiles import glob_files
from cloudet.data.records import read_record
from cloudet.data.survey.paths import SURVEY_RESULTS, result_path
from cloudet.data.survey.result_format import MEASURE_RESULTS


def survey_input_publications(root, replacements, *, preview=None):
    """Rebase only the matching inputs whose values a conversion preserved."""
    digests = {path.relative_to(root).as_posix(): (content_digest(before), content_digest(after), after)
               for path, (before, after) in replacements.items()}
    for path in glob_files(root / SURVEY_RESULTS, "*.json"):
        if ".bak." in path.name or ".source-" in path.name:
            continue
        planned = (preview or {}).get(path)
        contents = planned.converted if planned is not None else read_bytes(path)
        document = read_record(path, MEASURE_RESULTS, contents=contents)
        if path != result_path(root, document["body"]["solution_id"]):
            continue
        inputs = [_rebased_input(root, entry, digests) for entry in document["inputs"]]
        if inputs != document["inputs"]:
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"{path.name} points outside the project.")
            yield path, {**document, "inputs": inputs}


def _rebased_input(root, entry, digests):
    replacement = digests.get(entry["path"])
    if not entry.get("present", True) or replacement is None or entry["digest"] != replacement[0]:
        return entry
    _before, after, updated_bytes = replacement
    updated = {**entry, "digest": after}
    if "values" in entry:
        updated["values"] = measurement_input_version(root, entry, updated_bytes, byte_digest=after)
    return updated
