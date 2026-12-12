"""Display a survey in either the calculation frame or its chosen viewing frame."""

from dataclasses import replace

import numpy as np

from cloudet.gui.common.viewport import PointerRay
from cloudet.measure.frame import RigidFrame


class ViewCoordinates:
    """Keep rendering coordinates and pointer rays related by one rigid transform."""

    def __init__(self, viewport, redraw):
        self.viewport = viewport
        self.redraw = redraw
        self.frame = None
        self.signature = None
        self.survey_camera = None

    def points(self, points):
        """Place survey coordinates in the frame currently shown."""
        return points if self.frame is None else self.frame.apply_points(points)

    def survey_ray(self):
        """Read the viewport ray in the survey coordinates used for fitting."""
        ray = self.viewport.pointer_ray()
        if ray is None or self.frame is None:
            return ray
        return PointerRay(self.frame.inverse_points(ray.origin), self.frame.inverse_direction(ray.direction),
                          self.frame.inverse_direction(ray.up))

    def use(self, frame):
        """Adopt the chosen axes and keep Survey available with its original view."""
        signature = None if frame is None else (tuple(frame["origin_xyz"]), tuple(map(tuple, frame["rotation"])))
        if signature == self.signature:
            return
        previous = self.frame
        camera = self.viewport.camera_state()
        if frame is not None and previous is None:
            self.survey_camera = camera
        self.signature = signature
        self.frame = None if signature is None else RigidFrame(*signature)
        with self.viewport.rendering_held():
            self.redraw()
            if self.frame is None:
                if self.survey_camera is not None:
                    self.viewport.restore_camera(self.survey_camera)
                self.survey_camera = None
            elif camera is not None:
                self.viewport.restore_camera(self._aligned_camera(camera, previous))

    def _aligned_camera(self, camera, previous):
        eye, target, _ = camera.position
        if previous is not None:
            eye, target = previous.inverse_points(eye), previous.inverse_points(target)
        eye, target = self.frame.apply_points(eye), self.frame.apply_points(target)
        distance = float(np.linalg.norm(eye - target))
        direction = eye - target
        direction[2] = 0.
        length = float(np.linalg.norm(direction))
        side = direction / length if length > np.finfo(float).eps else np.array([1., 0., 0.])
        position = (tuple(target + side * distance), tuple(target), (0., 0., 1.))
        return replace(camera, position=position)
