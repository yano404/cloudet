"""Retain the freshness of a survey whose Build recipe values were preserved."""

from cloudet.data.files import content_digest, read_bytes
from cloudet.data.input_versions import measurement_input_version
from cloudet.data.osfiles import glob_files
from cloudet.data.records import read_record
from cloudet.data.survey.paths import SURVEY_RESULTS, result_path
from cloudet.data.survey.result_format import MEASURE_RESULTS


def survey_recipe_publications(root, recipe, previous, revised, *, preview=None):
    """Refresh matching recipe receipts while leaving every measured value intact."""
    relative = recipe.relative_to(root).as_posix()
    old_digest, new_digest = content_digest(previous), content_digest(revised)
    for path in glob_files(root / SURVEY_RESULTS, "*.json"):
        if ".bak." in path.name or ".source-" in path.name:
            continue
        planned = (preview or {}).get(path)
        contents = planned.converted if planned is not None else read_bytes(path)
        document = read_record(path, MEASURE_RESULTS, contents=contents)
        if path != result_path(root, document["body"]["solution_id"]):
            continue
        inputs = [
            _converted_recipe_input(root, entry, revised, new_digest)
            if entry["path"] == relative and entry.get("present", True) and entry["digest"] == old_digest
            else entry for entry in document["inputs"]
        ]
        if inputs != document["inputs"]:
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"{path.name} points outside the project.")
            yield path, {**document, "inputs": inputs}


def _converted_recipe_input(root, entry, data, digest):
    updated = {**entry, "digest": digest}
    if "values" in entry:
        updated["values"] = measurement_input_version(root, entry, data, byte_digest=digest)
    return updated
