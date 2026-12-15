"""Request a Review for a selected face or refresh the result on screen."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.core.array_backend import resolve_compute_backend
from cloudet.data.files import FileVersion
from cloudet.data.input_versions import file_states_version
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.data.settings import load_settings
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobName, JobOptions
from cloudet.gui.project_selection import OverlapKey
from cloudet.register import overlap_review
from cloudet.register.face_comparison import Gap
from cloudet.register.overlap_faces import LABELS, named_faces
from cloudet.register.overlap_review import OverlapLook, ReviewRules, review_result_key
from cloudet.register.review_blocks import ReviewBlocks
from cloudet.surfaces.face_sampling import OverlapFaceSamples


@dataclass(frozen=True)
class _ReviewOutput:
    """A calculated face, its gaps and the placement used to display them."""

    face: OverlapFaceSamples
    gaps: dict[str, Gap]
    to_world: Callable
    transforms: dict[str, np.ndarray]
    block_notice: str


@dataclass(frozen=True, eq=False)
class ReviewRequest:
    """Inputs that identify a calculation and the view it can update."""

    root: Path
    look: OverlapLook
    index: int
    placement: str
    registration: dict | None
    versions: str
    solution: str
    rules: ReviewRules
    writable: bool
    compute_backend: str
    cloud_sources: tuple

    @property
    def selection(self):
        """Identify the chosen scan pair, face and placement for this Review request."""
        return self.look.source, self.look.target, self.index, self.placement

    def calculate(self, job) -> _ReviewOutput | None:
        """Read the matching solution and calculate the specified face."""
        cancelled = job.cancelled
        if cancelled():
            return None
        snapshot = read_pose_snapshot(self.root)
        if not snapshot.matches(self.registration):
            raise UserError("The solution changed while opening Review. Choose the face again.")
        if _cloud_sources(self.root, self.look) != self.cloud_sources:
            raise UserError("The scan files changed. Choose the overlap again.")
        blocks = ReviewBlocks(self.writable, cancelled)
        paths = {name: source[0] for name, source in zip((self.look.source, self.look.target), self.cloud_sources)}
        try:
            surface, gaps, coordinates = overlap_review.face_review(
                self.root, self.look, self.index, self.placement, snapshot, values=self.rules,
                prepare_blocks=blocks.prepare, cancelled=cancelled, compute_backend=self.compute_backend,
                cloud_paths=paths,
            )
            face = replace(surface, compute_backend=self.compute_backend)
        except InterruptedError:
            if cancelled():
                return None
            raise
        if cancelled():
            return None
        return _ReviewOutput(face, gaps, coordinates, snapshot.pose.transforms, blocks.notice())


def _cloud_sources(root, look):
    catalogue = load_scans(root)
    names = (look.source, look.target)
    if catalogue is None or any(name not in catalogue for name in names):
        raise UserError("The scan files changed. Choose the overlap again.")
    paths = (resolve_cloud_path(root, catalogue.get(name)).resolve() for name in names)
    return tuple((path, FileVersion.at_path(path)) for path in paths)


class ReviewOperations:
    """Keep requested calculations and their presentation policy together."""

    def __init__(self, window, positions):
        self.window = window
        self.positions = positions

    def open_face(self, look, index, placement):
        """Open a face of the active overlap after its data is ready."""
        face = self._face(look, index)
        if not self.positions.overlap_card.is_current(look):
            raise UserError("Choose an overlap face in Positions first.")
        self.window.project_state.select_overlap_face((look.source, look.target), index, placement)
        request = self._prepare(look, index, placement, face)
        if request is None:
            self.window.register_panes.review_left_behind()
        else:
            self._start(request, self._show_selected, self._selected_is_current)

    def refresh_displayed(self):
        """Recalculate the displayed face without changing the active dock."""
        view = self.window.register_panes.face_review
        face = self._face(view.look, view.face_index)
        request = self._prepare(view.look, view.face_index, view.placement, face)
        if request is not None:
            self._start(request, self._show_refreshed, self._refreshed_is_current)

    @staticmethod
    def _face(look, index):
        faces = named_faces(look.found) if look is not None else ()
        if not 0 <= index < len(faces):
            raise UserError("choose an overlap first (its faces are found when it is chosen)")
        return faces[index]

    def _prepare(self, look, index, placement, face):
        window = self.window
        view = window.project_state.view
        root = Path(view.root)
        if face.kind == "curved":
            window.status(f"face {LABELS[index]}: not for this surface (its shape is not told: a plane or a cylinder is reviewed)", workspace="register")
            return None
        missing = [scan for scan in (look.source, look.target) if scan not in view.transforms]
        if missing:
            raise UserError(f"{', '.join(missing)} not registered: Adjust (and use the solution in Measure) first")
        compute = self._compute_backend(look, index)
        rules = ReviewRules.for_surface(view.settings, face.kind, compute)
        if ReviewRules.for_surface(load_settings(root), face.kind, compute) != rules:
            raise UserError("Review settings changed in another window. Reload them and choose the face again.")
        sources = _cloud_sources(root, look)
        if look.cloud_sources and sources != look.cloud_sources:
            raise UserError("The scan files changed. Choose the overlap again.")
        key = self._versions(look, index, placement, rules, sources)
        return ReviewRequest(root, look, index, placement, view.registration, key,
                             window.files.active_solution_name(), rules, not window.files.read_only, compute, sources)

    def _start(self, request, show, is_current):
        window = self.window
        panes = window.register_panes
        view = panes.face_review
        queue = window.job_queue
        reveal = window.dockset.request_reveal("review")
        inputs = window.project_state.request(JobName.REVIEW, request.selection, request.versions)

        def versions():
            try:
                kind = self._face(request.look, request.index).kind
                compute = self._compute_backend(request.look, request.index)
                values = ReviewRules.for_surface(load_settings(request.root), kind, compute)
                return self._versions(request.look, request.index, request.placement, values)
            except (OSError, ValueError):
                return None

        def current():
            return is_current(request)

        def done(result):
            if result is not None:
                panes.present_result(
                    JobName.REVIEW, lambda foreground: show(request, result, foreground=foreground),
                    current=lambda: current() and queue.accepts(inputs, versions), reveal=reveal,
                )

        view.begin_calculation(request, request.placement)
        face = self._face(request.look, request.index)
        message = overlap_review.review_start_message(request.root, request.look, request.index,
                                                      request.placement, surface=face.kind)
        window.show_owned_status(inputs, message, workspace="register", immediate=True)
        queue.submit(JobName.REVIEW, request.calculate, done, options=JobOptions(
                inputs=inputs,
                on_finished=lambda: view.end_calculation(request, visible=window.workspace == "register"),
                versions=versions,
                current=current,
                reuse=True,
                activity_title="ICP only" if request.placement == "alone" else None,
            ))

    def _compute_backend(self, look, index):
        if self._face(look, index).kind == "cylinder":
            return "numpy"
        return resolve_compute_backend(self.window.preferences.compute_backend, n_points=look.found.n_overlap)

    def _versions(self, look, index, placement, rules, sources=None):
        view = self.window.project_state.view
        paths = (transforms_path(view.root), covariance_path(view.root))
        files = tuple((path.resolve(), FileVersion.at_path(path)) for path in paths)
        sources = _cloud_sources(view.root, look) if sources is None else sources
        inputs = {"adjustment": view.adjustment_id, "read_files": file_states_version(files + sources),
                  "surface": look.source_version}
        return review_result_key(look, (index, placement), rules, self._compute_backend(look, index), inputs)

    def _present(self, request, result: _ReviewOutput, look, current):
        view = self.window.register_panes.face_review
        view.show_review(look, request.index, request.placement, result.face, result.gaps, request.solution,
                         result.to_world, transforms=result.transforms)
        view.mark_current(current)

    def _selected_is_current(self, request):
        selection = self.window.project_state.selection.first(OverlapKey)
        return (selection is not None and selection.matches((request.look.source, request.look.target))
                and (selection.face, selection.placement) == (request.index, request.placement)
                and self.positions.overlap_card.is_current(request.look))

    def _show_selected(self, request, result: _ReviewOutput, *, foreground):
        self._present(request, result, self.positions.look_result, True)
        if foreground:
            self.window.dockset.raise_("review")
            self.window.status(f"face {LABELS[request.index]} of {request.look.source} ↔ "
                               f"{request.look.target}: reviewed ({request.placement}){result.block_notice}",
                               workspace="register")

    def _refreshed_is_current(self, request):
        window = self.window
        view = window.register_panes.face_review
        return (view.look is request.look and (view.face_index, view.placement) == (request.index, request.placement)
                and Path(window.project_state.view.root) == request.root and window.files.active_solution_name() == request.solution)

    def _show_refreshed(self, request, result: _ReviewOutput, *, foreground):
        window = self.window
        view = window.register_panes.face_review
        current = view.matches_selection and self.positions.overlap_card.is_current(request.look)
        self._present(request, result, self.positions.look_result if current else request.look, current)
        if foreground:
            window.status(f"Review updated with points within {request.rules.review_band_mm:g} mm of the face."
                          f"{result.block_notice}", workspace="register")
