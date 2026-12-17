"""Name changed inputs in the Measure face card."""

from pathlib import Path

from cloudet.data.face_acquisition import is_face_acquisition_input
from cloudet.data.input_records import INPUTS
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.gui.common.input_names import input_name


_SHARED_INPUTS = ("scans", "markers", "photogrammetry", "photogrammetry_matches", "references", "edge_exclusions")
_INTERNAL_NAMES = {
    **{INPUTS[key]: input_name(key) for key in _SHARED_INPUTS},
    INPUTS["photo_objects"]: "face assignments",
    INPUTS["settings"]: "measurement settings",
    SURVEY_RECIPE.as_posix(): "measurement recipe",
}


def outdated_input_names(record):
    """Use project input names while keeping selected files and existing reasons."""
    solution = record.solution
    suffix = solution.suffix or ""
    find_inputs = {path for path in record.outdated_paths if is_face_acquisition_input(path, solution.identity)}
    names = {
        **_INTERNAL_NAMES,
        transforms_path("", suffix).as_posix(): "scan positions and orientations",
        covariance_path("", suffix).as_posix(): "adjustment uncertainty",
        **dict.fromkeys(find_inputs, "Find results"),
    }
    recipe_path = SURVEY_RECIPE.as_posix()
    for entry in record.inputs:
        selection = entry.get("recipe_selection")
        if selection is not None and (selection != recipe_path or entry["path"] != recipe_path):
            names.pop(selection, None)
            names.pop(entry["path"], None)

    labels = {}
    named_find = False
    for path in record.outdated_paths:
        filename = Path(path).name
        items = labels.setdefault(filename, [])
        if path in find_inputs and path in names:
            if named_find:
                continue
            named_find = True
        items.append(names.get(path, filename))
    displayed = (label for item in record.outdated_inputs for label in labels.get(item, (item,)))
    return ", ".join(displayed)
