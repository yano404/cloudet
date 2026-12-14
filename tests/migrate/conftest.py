"""A project directory for record conversion tests."""

import pytest

from cloudet.data.records import write_record
from cloudet.data.survey.paths import result_path
from cloudet.data.survey.result_format import MEASURE_RESULTS


@pytest.fixture
def project_root(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root


@pytest.fixture
def measurement_record(project_root):
    """Save a measurement with the supplied observations of earlier input files."""
    def save(inputs):
        identity = "measured"
        body = {
            "solution_id": identity, "frame": "as exported", "faces": {}, "comparisons": {},
            "point_samples": [], "warnings": [],
            "assembly": {"planes": {}, "lines": {}, "points": {}, "recipe": {}, "warnings": [], "measurements": []},
        }
        return write_record(result_path(project_root, identity), MEASURE_RESULTS, body, root=project_root,
                            inputs=[{"role": "input", "algorithm": "sha256", **entry} for entry in inputs])
    return save
