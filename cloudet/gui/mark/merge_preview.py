"""Keep the current Mark selection's merge preview ready beside the action."""

from dataclasses import dataclass, field

from PySide6.QtWidgets import QLabel, QSizePolicy

from cloudet.gui.common.jobs import JobPurpose
from cloudet.mark.plane_merge import MergeOpenings, measure_openings, merge_supports


@dataclass(frozen=True)
class _OpeningRequest:
    identity: tuple
    points: object = field(compare=False)
    supports: tuple = field(compare=False)


class MergePreview:
    """Measure openings on the worker queue and reuse the current result for Merge."""

    def __init__(self, page):
        self.page = page
        self.label = QLabel()
        self.label.setObjectName("muted")
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.label.setMinimumHeight(self.label.fontMetrics().height())
        self._request = None
        self.result = MergeOpenings()
        self._reads = page.window().job_queue.latest(
            JobPurpose.MERGE_PREVIEW, self._calculate, self._complete, report_as="merge opening",
        )

    def refresh(self, selected):
        """Reuse the previous preview until the point cloud, selection or fits change."""
        self._set_request(selected)
        if len(selected) < 2:
            self.label.clear()
        elif self.result is None:
            self.label.setText(f"{len(selected)} planes · checking opening…")
        elif self.result.maximum is None:
            self.label.setText(f"{len(selected)} planes · opening unavailable")
        else:
            self.label.setText(f"{len(selected)} planes · max opening {self.result.maximum.distance_mm:.3g} mm")
        self.label.setToolTip(self.label.text())

    def _set_request(self, selected):
        cloud = self.page.state.full_points
        model = self.page.window().project_state.mark
        if len(selected) < 2 or model is None or not len(cloud):
            self._reads.cancel(stop_running=True)
            self._request, self.result = None, MergeOpenings()
            return
        revisions = tuple((plane_id, model.plane(plane_id).digest) for plane_id in selected)
        identity = self.page.state.open_scan, id(cloud), revisions
        if self._request is not None and self._request.identity == identity:
            return
        fits = [self.page.edits.get_plane(plane_id) for plane_id in selected]
        supports = merge_supports(fits)
        self._request = _OpeningRequest(identity, cloud, supports)
        if len(supports) < 2:
            self._reads.cancel(stop_running=True)
            self.result = MergeOpenings()
        else:
            self.result = None
            self._reads.request(self._request)

    @staticmethod
    def _calculate(request):
        return lambda work: measure_openings(request.points, request.supports, work.cancelled)

    def _complete(self, request, worker):
        if self._request != request:
            return
        self.result = worker.result if worker.error is None else MergeOpenings()
        self.page.browser.sync_action_states()

    def close(self):
        """Stop an outstanding opening calculation as the page closes."""
        self._reads.cancel(stop_running=True)
