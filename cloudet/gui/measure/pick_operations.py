"""Dispatch a Measure Pick through the common window job sequence."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.data.object_storage import ANY_OBJECTS_VERSION
from cloudet.core.array_backend import resolve_compute_backend
from cloudet.gui.common.depth_candidates import DepthCandidates
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.viewport import PointerRay
from cloudet.measure.pick_assignment import save_pick
from cloudet.measure.pick_surface import collect_pick, find_ray_surfaces
from cloudet.measure.survey_workflow import refit_after_edit


@dataclass(frozen=True, eq=False)
class PickView:
    """A camera ray, its displayed points and the input version it came from."""

    ray: PointerRay
    root: Path
    display: dict
    poses: dict
    revision: int
    radius_mm: float
    compute_backend: str

    def matches(self, previous):
        """Whether the pointer still names the last ray in the same placed scans."""
        return (previous is not None and self.root == previous.root and self.revision == previous.revision
                and self.radius_mm == previous.radius_mm and self.display.keys() == previous.display.keys()
                and all(points is previous.display[scan] for scan, points in self.display.items())
                and all(np.array_equal(matrix, previous.poses[scan]) for scan, matrix in self.poses.items())
                and np.allclose(self.ray.origin, previous.ray.origin)
                and np.allclose(self.ray.direction, previous.ray.direction))


class PickOperations:
    """Own the selected candidate on the ray and deliver the fitted destination."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.controls = page.next_pick
        self.view = None
        self.candidates = DepthCandidates()
        self.controls.back.clicked.connect(lambda: self.cycle(-1))
        self.controls.forward.clicked.connect(lambda: self.cycle(1))
        self.window.keys.add_view_keys("measure", self.window.view3d.plotter,
                                       {"p": lambda: self.window.guard(self.start, workspace="measure")})

    def cycle(self, step):
        """Choose which surface the next Pick will add from the same ray."""
        self.candidates = self.candidates.step(step)
        self.controls.show_depth(self.candidates.index, len(self.candidates.layers))

    def start(self):
        """Read the active viewport and begin one input-owning Pick."""
        self.window.files.require_editable()
        ray = self.page.survey_ray()
        placed = self.page.placed
        revision = self.window.project_state.view
        shown_points = placed.points
        display = {scan: shown_points[scan] for scan in placed.scans_shown if scan in shown_points}
        if ray is None or not display:
            raise UserError("Place the pointer on a visible scan and press P.")
        if len(display) != len(placed.scans_shown):
            raise UserError("Wait for the visible scans to finish loading.")
        destination = self.controls.destination.currentData()
        version = self.page.require_object_listing() if destination is not None else ANY_OBJECTS_VERSION
        survey_poses = self.page.survey_poses()
        poses = {scan: survey_poses[scan] for scan in display}
        compute = resolve_compute_backend(self.window.preferences.compute_backend,
                                          n_points=sum(len(points) for points in display.values()))
        view = PickView(ray, revision.root, display, poses, revision.input_revision,
                        revision.settings.detection.local_radius_mm, compute)
        self.window.status_now("Picking the surface from the visible scans …", workspace="measure")
        self.window.run_steps("Measure Pick", self._steps(view, destination, version), workspace="measure")

    def _steps(self, view, destination, version):
        ray, root = view.ray, view.root
        try:
            if not view.matches(self.view):
                surfaces = yield partial(find_ray_surfaces, view.display, view.poses, ray.origin,
                                         ray.direction, view.radius_mm)
                self.candidates = DepthCandidates(tuple(surfaces))
            self.view = view
            self.controls.show_depth(self.candidates.index, len(self.candidates.layers))
            surface = self.candidates.current
            if surface is None:
                self.window.status("No surface under the pointer.", workspace="measure")
                return
            self.window.status("Reading nearby points in the visible scans …", workspace="measure")
            picked = yield partial(collect_pick, root, surface, tuple(view.display), view.display, ray.direction,
                                   ray.up, cancelled=lambda: self.window.closed, compute_backend=view.compute_backend)
            assignment = yield partial(save_pick, root, picked, destination=destination, expected_version=version)
        except (OSError, ValueError) as error:
            self.window.status(f"Pick could not finish: {error}", workspace="measure")
            return
        if assignment.face_id is None:
            self.window.status(assignment.reason, workspace="measure")
            return
        if not any(assignment.counts.values()):
            self.window.status(f"{self.page.face_name(assignment.face_id)} · no new points", workspace="measure")
            return
        self.page.apply_objects(assignment.objects, refitting=True)
        self.page.browser.choose_face(assignment.face_id)
        title = self.page.face_name(assignment.face_id)
        self.window.status(f"Measuring {title} …", workspace="measure")
        try:
            record = yield partial(refit_after_edit, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Pick saved. Measure could not finish: {error}", workspace="measure")
            return
        self.page.faces.show_record(record)
        counts = " · ".join(f"{scan} +{count:,} points" for scan, count in assignment.counts.items() if count)
        self.window.status(" · ".join((title, assignment.reason, counts, "fitted and saved", *assignment.notices)),
                           workspace="measure")
