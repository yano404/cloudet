"""Remember Mark's geometry while another presentation owns the viewport."""

from cloudet.gui.common.scene import SceneData
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.gui.common.viewport_sessions import ViewPresentation


class MarkScene:
    """Keep Mark's active scan geometry independently of its native canvas."""

    def __init__(self, viewport, sessions):
        self.viewport = viewport
        self.sessions = sessions
        self.presentation = ViewPresentation(show_caption=False, start=self.show)
        self._content = SceneContent(fit=CameraFit.KEEP)

    def update(self, content):
        """Record the current scan geometry and show it when Mark is active."""
        previous = self._content
        self._content = content
        if (self.sessions.active is self.presentation
                and (previous.clouds, previous.meshes, previous.labels) != (content.clouds, content.meshes, content.labels)):
            self._draw()

    def show(self):
        """Show the stored geometry when the presentation is activated."""
        self.viewport.draw_overlays((), render=False)
        self._draw()

    def _draw(self):
        self.viewport.update_geometry(SceneData(self._content, (), {}, {}))
