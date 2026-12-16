"""One Find key must not identify two different confirmed results."""

from dataclasses import replace

import pytest

from cloudet.data.face_acquisition import (
    FACE_ACQUISITION, adopt_cached_face_acquisition, cached_face_acquisition_path, face_acquisition_path,
    load_face_acquisition, read_acquisition_index, save_face_acquisition,
)
from cloudet.data.files import track_publications
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.records import InvalidRecord, read_record, write_record
from cloudet.measure import find_faces as discovery
from cloudet.measure.find_faces import find_faces
from cloudet.measure.measure_records import load_active_survey, read_active_survey
from cloudet.measure.survey_workflow import run_survey
from tests.support.survey_testbed import photogrammetry_search_project


@pytest.fixture
def acquired_project(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    found = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    active = face_acquisition_path(root, found.solution)
    cached = cached_face_acquisition_path(root, found.solution, found.result_key)
    assert active.is_file() and cached.is_file() and found.faces["top"].sources
    return root, found, active, cached


def _without_sources(acquisition):
    altered = replace(acquisition.faces["top"], sources=())
    return replace(acquisition, faces={**acquisition.faces, "top": altered})


@pytest.mark.parametrize("missing", ["neither", "active", "retained"])
@pytest.mark.parametrize("conflict", ["adopted sources", "point cloud version"])
def test_conflicting_confirmed_result_is_refused_before_any_publication(acquired_project, missing, conflict):
    root, found, active, cached = acquired_project
    if missing == "active":
        active.unlink()
    elif missing == "retained":
        cached.unlink()
    targets = (active, cached, operation_history_path(root))
    before = tuple(path.read_bytes() if path.is_file() else None for path in targets)
    writes = []
    altered = _without_sources(found) if conflict == "adopted sources" else replace(found, scan_input_version=None)

    with track_publications(lambda _source, destination: writes.append(destination)):
        with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
            save_face_acquisition(root, altered)

    assert not writes
    assert tuple(path.read_bytes() if path.is_file() else None for path in targets) == before


def test_find_checks_confirmed_results_before_staging_its_operation(acquired_project, monkeypatch):
    root, _, active, cached = acquired_project
    targets = (active, cached, operation_history_path(root))
    before = tuple(path.read_bytes() for path in targets)
    original = discovery._acquisition_record
    monkeypatch.setattr(discovery, "_acquisition_record", lambda *args: _without_sources(original(*args)))
    writes = []

    with track_publications(lambda _source, destination: writes.append(destination)):
        with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
            find_faces(root, cancelled=lambda: False, progress=lambda *_: None)

    assert not set(writes).intersection(targets)
    assert tuple(path.read_bytes() for path in targets) == before


@pytest.mark.parametrize("differing", ["active", "retained"])
@pytest.mark.parametrize("conflict", ["adopted sources", "point cloud version"])
def test_existing_different_confirmed_results_are_not_chosen_or_restored(acquired_project, differing, conflict):
    root, found, active, cached = acquired_project
    run_survey(root)
    path = active if differing == "active" else cached
    original = read_record(path, FACE_ACQUISITION)
    if conflict == "adopted sources":
        original["body"]["faces"]["top"]["sources"] = []
    else:
        del original["body"]["scan_input_version"]
    write_record(path, FACE_ACQUISITION, original["body"], root=root, inputs=original["inputs"])
    files = (active, cached, operation_history_path(root))
    before = tuple(path.read_bytes() for path in files)

    for key in (None, found.result_key):
        with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
            read_acquisition_index(root, found.solution, result_key=key)
    with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
        adopt_cached_face_acquisition(root, found.solution, found.result_key)
    with pytest.raises(InvalidRecord, match="same key have different confirmed contents"):
        run_survey(root)
    assert read_active_survey(root).refit_block == "Saved Find results could not be read."
    assert not load_active_survey(root).is_current
    assert tuple(path.read_bytes() for path in files) == before


def test_repeated_find_keeps_confirmed_contents_when_candidates_change(acquired_project):
    root, found, active, cached = acquired_project
    retained = cached.read_bytes()
    top = replace(found.faces["top"], candidates=None)
    save_face_acquisition(root, replace(found, faces={**found.faces, "top": top}))
    current = read_record(active, FACE_ACQUISITION)
    assert "candidates" not in current["body"]["faces"]["top"]
    write_record(active, FACE_ACQUISITION, current["body"], root=root, created="2000-01-01T00:00:00Z", inputs=())
    assert load_face_acquisition(root, found.solution).faces["top"].scans == top.scans

    again = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)

    assert again.result_key == found.result_key and cached.read_bytes() == retained
    assert read_record(active, FACE_ACQUISITION)["body"] == read_record(cached, FACE_ACQUISITION)["body"]
