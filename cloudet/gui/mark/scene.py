"""Remember Mark's geometry while another presentation owns the viewport."""

from cloudet.gui.common.scene import SceneData
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.gui.common.viewport_sessions import ViewPresentation


class MarkScene:
    """Keep Mark's active scan geometry independently of its native canvas."""

    def __init__(self, viewport, sessions, receive_mark):
        self.viewport = viewport
        self.sessions = sessions
        self.presentation = ViewPresentation(show_caption=False, start=self.show, receive_mark=receive_mark)
        self._content = SceneContent(fit=CameraFit.KEEP)

    def update(self, content, *, camera=None):
        """Record the current scan geometry and show it when Mark is active."""
        previous = self._content
        self._content = content
        if self.sessions.active is not self.presentation:
            return
        changed = _geometry(previous) != _geometry(content)
        if changed or camera is not None:
            self._draw(camera=camera, geometry_changed=changed)

    def show(self):
        """Show the stored geometry when the presentation is activated."""
        self.viewport.draw_overlays((), render=False)
        self._draw()

    def _draw(self, *, camera=None, geometry_changed=True):
        data = SceneData(self._content, (), {}, {}) if geometry_changed else None
        self.viewport.update_geometry(data, camera=camera)


def _geometry(content):
    return (content.clouds, content.meshes, content.labels, content.strokes, content.points, content.targets,
            content.on_pick)
