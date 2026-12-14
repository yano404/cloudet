"""Review reasons survive reading both versions of a saved Measure result."""


import json
import pytest

from cloudet.data.records import UnsupportedRecord
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.review_sources import review_sources
from cloudet.data.survey.investigations import Investigation
from cloudet.measure.survey_workflow import run_survey
from cloudet.migrate.project_formats import migrate_project
from tests.support.survey_testbed import picked_project


@pytest.fixture
def result_file(tmp_path):
    picked_project(tmp_path)
    return run_survey(tmp_path).saved


def _with_register_reason(result_file, version):
    doc = json.loads(result_file.read_bytes())
    doc["version"] = version
    row = doc["body"]["comparisons"]["front"][0]
    if version == 1:
        row.pop("investigation")
        row["advice"] = "Open scan in Register and check this face's assignment."
    else:
        row["investigation"] = "register"
    result_file.write_text(json.dumps(doc))
    return result_file.read_bytes()


@pytest.mark.parametrize("version", [1, 2])
def test_saved_reason_resolves_investigation(result_file, tmp_path, version):
    """Saved reason resolves to the same investigation."""
    _with_register_reason(result_file, version)
    migrate_project(tmp_path)
    source, = review_sources(load_active_survey(tmp_path), "front")

    assert source.investigation is Investigation.REGISTER


def test_old_result_needs_conversion(result_file, tmp_path):
    original = _with_register_reason(result_file, 1)
    with pytest.raises(UnsupportedRecord, match="unsupported version"):
        load_active_survey(tmp_path)

    assert result_file.read_bytes() == original


def test_conversion_keeps_original(result_file, tmp_path):
    original = _with_register_reason(result_file, 1)
    migrate_project(tmp_path)

    assert result_file.with_suffix(".v1.bak.json").read_bytes() == original


def test_results_store_reason_code(result_file):
    """New results store the reason without the wording."""
    document = json.loads(result_file.read_bytes())
    source, = document["body"]["comparisons"]["front"]

    assert (document["version"], source["investigation"], "advice" in source) == (2, "one_source", False)


def test_unknown_note_has_no_reason(result_file, tmp_path):
    """Free text that has no recognised comparison code stays in the record."""
    _with_register_reason(result_file, 1)
    document = json.loads(result_file.read_bytes())
    document["body"]["comparisons"]["front"][0]["advice"] = "Unrecognised earlier note."
    result_file.write_text(json.dumps(document))
    migrate_project(tmp_path)

    source, = review_sources(load_active_survey(tmp_path), "front")
    assert source.investigation is None
