"""Switch presentations without replacing the native viewport."""

from dataclasses import dataclass, field
from typing import Callable

from .placed_scans import PlacedScans


@dataclass(eq=False)
class ViewPresentation:
    """The controls, picking policy and camera for one presentation."""

    show_caption: bool
    axes_options: dict = field(default_factory=dict)
    axes_size: int | None = None
    start: Callable | None = None
    receive_mark: Callable | None = None
    point_picker: Callable | None = None
    controls: object = None
    prompt: object = None
    camera: object = None


class ViewportSessions:
    """Apply a presentation's controls and remember its camera on departure."""

    def __init__(self, viewport, initial):
        self.viewport = viewport
        self.active = initial
        initial.camera = viewport.camera_state()
        self._default = initial.camera
        self._display_cache = {}
        self._placed = []

    def bind_placed(self, presentation, project, queue, *, preferences, workspace, can_cache, status, status_now):
        """Share display arrays while each placed scene owns its requests and selection."""
        placed = PlacedScans(
            self.viewport, project, queue, display_cache=self._display_cache, workspace=workspace,
            is_visible=lambda: presentation is self.active, can_cache=can_cache,
            preferences=preferences, status=status, status_now=status_now,
        )
        self._placed.append(placed)
        return placed

    def close(self):
        """Release the scenes and shared display arrays after stopping their reads."""
        self.active = None
        for placed in self._placed:
            placed.clear_project()
        self._placed.clear()

    def discard_unmounted_scene(self, placed):
        """Drop a failed workspace's scene while keeping the shared display arrays."""
        placed.pause_loading()
        self._placed.remove(placed)

    def attach_controls(self, presentation, widget, point_picker=None):
        """Mount a presentation's controls once and enable its point picker if active."""
        presentation.controls = widget
        presentation.point_picker = point_picker
        active = presentation is self.active
        self.viewport.mount_controls(widget, visible=active)
        if active and point_picker is not None:
            self.viewport.pick_points(point_picker)

    def attach_prompt(self, presentation, widget):
        """Mount a prompt that is hidden when its presentation leaves the view."""
        presentation.prompt = self.viewport.mount_prompt(widget, visible=presentation is self.active)

    def select(self, presentation):
        """Activate the chosen presentation, retaining each presentation's point of view."""
        previous = self.active
        if previous is presentation:
            return
        self.active = presentation
        if previous is not None:
            previous.camera = self.viewport.camera_state()
            if previous.controls is not None:
                previous.controls.hide()
            if previous.prompt is not None:
                previous.prompt.widget.hide()
        self.viewport.clear_picking()
        self.viewport.caption.setVisible(presentation is None or presentation.show_caption)
        if presentation is None:
            return
        if presentation.controls is not None:
            presentation.controls.show()
        self.viewport.configure_view(presentation.axes_options, presentation.axes_size, presentation.receive_mark)
        if presentation.point_picker is not None:
            self.viewport.pick_points(presentation.point_picker)
        if presentation.start is not None:
            presentation.start()
        camera = presentation.camera if presentation.camera is not None else self._default
        if camera is not None:
            self.viewport.restore_camera(camera)
