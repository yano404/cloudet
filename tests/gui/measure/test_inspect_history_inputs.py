"""Associate Inspect reads with the displayed input source, even for equal fits."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest

from cloudet.data.objects import Objects
from cloudet.gui.measure.face_details import DisplayedFit, FaceDetails
from cloudet.gui.measure.inspection_view import InspectionView, _InspectionInputs
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.measure.timeline_view import TimelineView
from cloudet.gui.project_state import ProjectState
from cloudet.measure.face_inputs import FitCatalogue
from cloudet.measure.measure_records import RecordedSurvey


def test_a_live_result_cannot_adopt_inspect_reads_for_an_equal_historical_record(monkeypatch):
    project = ProjectState()
    live = RecordedSurvey(None, {}, ())
    past = replace(live)
    assert past is not live and past == live
    historical_catalogue = FitCatalogue(Objects(), None)
    history = DisplayedFit(past, historical_catalogue)
    selected = SimpleNamespace(face_id="front", revision=1)
    messages = []
    page = SimpleNamespace(catalogue_selection=selected)
    details = SimpleNamespace(page=page, displayed_fit=history, residuals=SimpleNamespace(clear=messages.append))
    page.faces = details
    inspection = SimpleNamespace(window=SimpleNamespace(project_state=project), record=past, page=page)
    failed = SimpleNamespace(error=ValueError("historical result"), result=None)
    inputs = _InspectionInputs(past, None, None, historical_catalogue)
    review = project.request("inspection", ("project", inputs, history))
    plots = project.request("measure residuals", ("project", history, "front"), (1,))
    monkeypatch.setattr("cloudet.gui.measure.inspection_view.objects_version", lambda _root: "live-version")

    assert InspectionView._current(inspection, review)
    FaceDetails._map_done(details, plots, failed)
    assert messages == ["historical result"]

    details.displayed_fit = DisplayedFit(live)
    inspection.record = live
    assert not InspectionView._current(inspection, review)
    FaceDetails._map_done(details, plots, failed)
    assert messages == ["historical result"]

    inputs = _InspectionInputs(live, None, "live-version")
    review = project.request("inspection", ("project", inputs, details.displayed_fit))
    assert InspectionView._current(inspection, review)


def _ignore(*_args, **_kwargs):
    pass


@pytest.mark.parametrize("reload_current", [True, False])
def test_projection_reselection_waits_for_the_matching_record(monkeypatch, reload_current):
    project = ProjectState()
    window = SimpleNamespace(project_state=project, files=SimpleNamespace(read_only=False),
                             status_line=SimpleNamespace(clear_owned=_ignore))
    choice = SimpleNamespace(face_id="front", face_title="Front", revision=1,
                             face=SimpleNamespace(id="front", decisions=SimpleNamespace(excluded_scans=())))
    page = SimpleNamespace(window=window, catalogue_selection=choice, selected_face="front", stage=MeasureStage.INSPECT,
                           show_stage_panes=_ignore, show_fit_usage=_ignore,
                           assembly=SimpleNamespace(editing_history=False),
                           viewport=SimpleNamespace(refresh_scene=_ignore, show_scans=_ignore),
                           face_search=SimpleNamespace(result=lambda _identity: None))
    details = FaceDetails.__new__(FaceDetails)
    details.page, details.project, details.window = page, project, window
    details.displayed_fit = details.retained = None
    details.record_reads = SimpleNamespace(cancel=_ignore)
    map_requests = []
    details.map_reads = SimpleNamespace(cancel=_ignore, request=map_requests.append)
    details.switch_reads = SimpleNamespace(cancel=_ignore)
    details.card = SimpleNamespace(present=_ignore, setVisible=_ignore)
    details.review = SimpleNamespace(clear=_ignore)
    details.residuals = SimpleNamespace(clear=_ignore)
    details._sources_text = lambda *_: ""
    page.faces = details
    findings_requests = []
    inspection = SimpleNamespace(page=page, window=window, ready=False, reads=SimpleNamespace(
        cancel=_ignore, request=findings_requests.append), show_pending=_ignore, show_result=_ignore, issues=())
    inspection.refresh = partial(InspectionView.refresh, inspection)
    page.inspection = inspection
    monkeypatch.setattr("cloudet.gui.measure.face_details.review_sources", lambda *_: ())
    monkeypatch.setattr("cloudet.gui.measure.inspection_view.objects_version", lambda _root: "live-version")
    record = SimpleNamespace(is_current=True, face=lambda _: SimpleNamespace(plane=object()))
    live = SimpleNamespace(**vars(record))
    assert live == record
    timeline = SimpleNamespace(window=window, page=page, preview=None, reads=SimpleNamespace(cancel=_ignore),
                               current=SimpleNamespace(setEnabled=_ignore))

    callbacks = []
    def reselect(_objects=None):
        callbacks.append((timeline.preview, details.record))
        details.select(choice)

    page.browser = SimpleNamespace(model=SimpleNamespace(show_catalogue_projection=reselect))
    page.catalogue = SimpleNamespace(show_timeline_projection=reselect, refresh=reselect)
    details.show_record(live)
    first_objects, second_objects = Objects(), Objects()
    first = SimpleNamespace(record=record, catalogue=FitCatalogue(first_objects, None), objects=first_objects,
                            adjustment=None, transforms={"scan": object()})
    second = SimpleNamespace(record=record, catalogue=FitCatalogue(second_objects, None), objects=second_objects,
                             adjustment=None, transforms=first.transforms)

    TimelineView._show_preview_state(timeline, first)
    first_map, first_inspection = map_requests[-1], findings_requests[-1]
    assert first_map.selection[1].catalogue is first.catalogue
    assert first_inspection.selection[1].catalogue is first.catalogue
    assert InspectionView._current(inspection, first_inspection)

    TimelineView._show_preview_state(timeline, second)
    second_map, second_inspection = map_requests[-1], findings_requests[-1]
    assert second_map.selection[1].catalogue is second.catalogue
    assert second_inspection.selection[1].catalogue is second.catalogue
    assert not InspectionView._current(inspection, first_inspection)
    assert InspectionView._current(inspection, second_inspection)
    assert len(map_requests) == len(findings_requests) == 3

    TimelineView.show_current_state(timeline, reload=reload_current)
    assert [state for state, _ in callbacks] == [first, first, second, second] + [None] * (2 + reload_current)
    assert all(active_record is None for _, active_record in callbacks)
    assert details.displayed_fit is None
    assert len(map_requests) == len(findings_requests) == 3
    assert not InspectionView._current(inspection, second_inspection)
    details.show_record(live)
    assert map_requests[-1].selection[1].record is live
    assert map_requests[-1].selection[1].catalogue is None
    assert findings_requests[-1].selection[1].catalogue is None
