"""Review reasons survive reading both versions of a saved Measure result."""

import json

import pytest

from cloudet.gui.measure.face_review import FaceReview
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.review_sources import review_sources
from cloudet.measure.source_comparison import Investigation
from cloudet.measure.survey_workflow import run_survey
from survey_testbed import picked_project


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
def test_saved_reason_offers_the_same_register_action(result_file, tmp_path, qtbot, version):
    _with_register_reason(result_file, version)
    sources = review_sources(load_active_survey(tmp_path), "front")
    review = FaceReview()
    qtbot.addWidget(review)
    review.present("Front", sources, (), rules=None, can_edit=True)
    review.table.selectRow(0)

    assert review.table.item(0, 7).text() == "Its alignment → Register"
    with qtbot.waitSignal(review.open_scan, check_params_cb=lambda scan: scan == "scan"):
        review.scan_button.click()


def test_reading_v1_leaves_the_saved_bytes_in_place(result_file, tmp_path):
    original = _with_register_reason(result_file, 1)
    record = load_active_survey(tmp_path)

    assert review_sources(record, "front")[0].investigation is Investigation.REGISTER
    assert result_file.read_bytes() == original


def test_saving_v2_retains_the_previous_v1_record(result_file, tmp_path):
    original = _with_register_reason(result_file, 1)
    run_survey(tmp_path)

    assert result_file.with_suffix(".v1.bak.json").read_bytes() == original


def test_new_results_store_the_reason_without_the_wording(result_file):
    document = json.loads(result_file.read_bytes())
    source, = document["body"]["comparisons"]["front"]

    assert (document["version"], source["investigation"], "advice" in source) == (2, "one_source", False)


def test_v1_reason_does_not_depend_on_current_wording(result_file, tmp_path, monkeypatch):
    _with_register_reason(result_file, 1)
    monkeypatch.setattr(Investigation, "message", lambda reason, scan=None: "Revised wording")

    source, = review_sources(load_active_survey(tmp_path), "front")
    assert source.investigation is Investigation.REGISTER
