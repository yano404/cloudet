"""Dispatch a Measure Pick through the common window job sequence."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.core.array_backend import resolve_compute_backend
from cloudet.gui.common.depth_candidates import DepthCandidates
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.viewport import PointerRay
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.pick_assignment import save_pick
from cloudet.measure.pick_surface import collect_pick, find_ray_surfaces
from cloudet.measure.survey_workflow import refit_after_edit
from cloudet.data.object_undo import reversible_object_edit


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
        self.last_pick = None
        self.candidates = DepthCandidates()
        self.controls.back.clicked.connect(lambda: self.cycle(-1))
        self.controls.forward.clicked.connect(lambda: self.cycle(1))
        self.window.keys.add_view_keys("measure", self.window.view3d.plotter, {
            "p": lambda: self.window.guard(self.start, workspace="measure"),
            "less": lambda: self.cycle(-1),
            "greater": lambda: self.cycle(1),
        })

    def cycle(self, step):
        """Replace the most recent Pick with a different layer of the same ray."""
        chosen = self.candidates.step(step)
        if chosen is self.candidates:
            return
        self.candidates = chosen
        self.controls.show_depth(chosen.index, len(chosen.layers))
        if self.last_pick is not None:
            self.window.guard(lambda: self.start(replace_depth=True), workspace="measure")

    def start(self, *, replace_depth=False):
        """Read the active viewport and begin one input-owning Pick."""
        self.window.files.require_editable()
        if self.page.stage is not MeasureStage.FACES:
            raise UserError("Open Faces to add scan points with P.")
        ray = self.view.ray if replace_depth else self.page.viewport.survey_ray()
        placed = self.page.viewport.placed
        revision = self.window.project_state.view
        shown_points = placed.points
        display = {scan: shown_points[scan] for scan in placed.scans_shown if scan in shown_points}
        if ray is None or not display:
            raise UserError("Place the pointer on a visible scan and press P.")
        if len(display) != len(placed.scans_shown):
            raise UserError("Wait for the visible scans to finish loading.")
        destination = self.page.selected_face
        if destination is None:
            raise UserError("Select a face in the Objects tree or make a New face before pressing P.")
        objects_version = self.page.catalogue.require_version() if not replace_depth else None
        survey_poses = self.page.viewport.survey_poses()
        hidden = tuple(scan for scan in survey_poses if scan not in display)
        poses = {scan: survey_poses[scan] for scan in display}
        compute = resolve_compute_backend(self.window.preferences.compute_backend,
                                          n_points=sum(len(points) for points in display.values()))
        view = PickView(ray, revision.root, display, poses, revision.input_revision,
                        revision.settings.detection.local_radius_mm, compute)
        replacement = None
        if replace_depth:
            target, saved = self.last_pick
            if not view.matches(self.view) or target != destination:
                raise UserError("The view or face changed. Press P to select a new ray.")
            replacement = saved
        else:
            self.last_pick = None
        self.window.status_now("Picking the surface from the visible scans …", workspace="measure")
        steps = self._steps(view, destination, objects_version, hidden, replacement)
        self.window.run_steps("Measure Pick", steps, workspace="measure")

    def _steps(self, view, destination, objects_version, hidden, replacement):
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
            save = partial(save_pick, root, picked, destination=destination, expected_version=objects_version,
                           replace_pick=replacement)
            assignment, undo = yield partial(reversible_object_edit, root, save,
                                             catalogue=_picked_catalogue, authored=True)
        except (OSError, ValueError) as error:
            self.window.status(f"Pick could not finish: {error}", workspace="measure")
            return
        if assignment.face_id is None:
            self.window.status(assignment.reason, workspace="measure")
            return
        if not any(assignment.counts.values()) and assignment.edit is None:
            self.window.status(f"{self.page.face_name(assignment.face_id)} · no new points", workspace="measure")
            return
        self.last_pick = (destination, assignment.edit) if assignment.edit is not None else None
        self.window.catalogue_edits.remember("Picked points", root, undo, refit=partial(refit_after_edit, root))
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
        notices = (*assignment.notices, *(f"{scan} is hidden: its points were not picked" for scan in hidden))
        self.window.status(" · ".join((title, counts, "fitted and saved", *notices)),
                           workspace="measure")


def _picked_catalogue(assignment):
    return assignment.objects
