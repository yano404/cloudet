"""Read the inputs of an adjustment and retain the revisions it used."""

from cloudet.data.files import capture_reads, project_writer
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.settings import load_settings
from cloudet.register.results import adjust_project


def adjustment_with_inputs(root, params):
    """Compute an unsaved adjustment for one set of settings and return its input versions."""
    with project_writer(root), capture_reads() as records:
        if load_settings(root).registration != params:
            raise ValueError("Registration settings changed. Run Pre-check again.")
        result = adjust_project(root, params, save=False)
        return result, InputSnapshot(root, records).versions()
