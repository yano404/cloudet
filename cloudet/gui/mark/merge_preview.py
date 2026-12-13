"""Keep the current Mark selection's merge preview ready beside the action."""

from dataclasses import dataclass
from html import escape

import numpy as np

from PySide6.QtCore import Qt

from PySide6.QtWidgets import QLabel, QSizePolicy

from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.mark.plane_merge import MergeOpenings, measure_openings, merge_supports


@dataclass(frozen=True, eq=False)
class _OpeningRequest:
    scan: str
    plane_versions: tuple
    points: np.ndarray
    supports: tuple


class MergePreview:
    """Measure openings on the worker queue and reuse the current result for Merge."""

    def __init__(self, page):
        self.page = page
        self.label = QLabel()
        self.label.setObjectName("muted")
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.label.setMinimumHeight(self.label.fontMetrics().height())
        self.label.setTextFormat(Qt.RichText)
        self.label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.label.linkActivated.connect(self._retry)
        self._error = None
        self._request = None
        self.result = MergeOpenings()
        self._reads = page.window().job_queue.latest(
            JobPurpose.MERGE_PREVIEW, self._calculate, self._complete, options=RequestOptions(report_as="merge opening"),
        )

    def refresh(self, selected):
        """Reuse the previous preview until the point cloud, selection or fits change."""
        self._set_request(selected)
        if self._error is not None:
            self.label.setText('Opening check failed · <a href="retry">Try again</a>')
            self.label.setToolTip(escape(self._error))
            return
        if len(selected) < 2:
            self.label.clear()
        elif self.result is None:
            self.label.setText(f"{len(selected)} planes · checking opening…")
        elif self.result.maximum is None:
            self.label.setText(f"{len(selected)} planes · opening unavailable")
        else:
            self.label.setText(f"{len(selected)} planes · up to {self.result.maximum.distance_mm:.3g} mm apart")
        self.label.setToolTip(self.label.text())

    def _set_request(self, selected):
        cloud = self.page.state.full_points
        model = self.page.window().project_state.mark
        if len(selected) < 2 or model is None or not len(cloud):
            self._reads.cancel(stop_running=True)
            self._request, self.result = None, MergeOpenings()
            self._error = None
            return
        revisions = tuple((plane_id, model.plane(plane_id).digest) for plane_id in selected)
        scan = self.page.state.open_scan
        current = self._request
        if current is not None and current.scan == scan and current.points is cloud and current.plane_versions == revisions:
            return
        fits = [self.page.edits.get_plane(plane_id) for plane_id in selected]
        supports = merge_supports(fits)
        self._request = _OpeningRequest(scan, revisions, cloud, supports)
        self._error = None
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
        if self._request is not request:
            return
        self.result = worker.result if worker.error is None else None
        self._error = (str(worker.error) or type(worker.error).__name__) if worker.error is not None else None
        self.page.browser.sync_action_states()

    def _retry(self, _link):
        if self._error is None:
            return
        window = self.page.window()

        def check_again():
            self._request = None
            self.page.browser.sync_action_states()

        window.guard(check_again, workspace="mark")

    def unchecked_reason(self):
        """Explain why the result does not cover every pair in the selection."""
        if self._request is None:
            return "the scan points are unavailable"
        count = len(self._request.plane_versions)
        if len(self._request.supports) != count:
            return "some planes have no fit with enough points"
        if len(self.result.measurements) < count * (count - 1) // 2:
            return "some fitted planes have no measurable opening"
        return None

    def close(self):
        """Stop an outstanding opening calculation as the page closes."""
        self._reads.cancel(stop_running=True)
