"""Keep the project's position visibility in window preferences."""

from hashlib import sha256


class PositionVisibility:
    """Share which positions are included in the placed views."""

    def __init__(self, settings):
        self._settings = settings
        self._key = None
        self._hidden = set()

    def load(self, root):
        """Read visibility for an opened project."""
        project = sha256(bytes(root.resolve())).hexdigest()
        self._key = f"position-overview/{project}/hidden"
        self._hidden = set(self._settings().value(self._key, [], type=list))

    def includes(self, position_id):
        """Whether the position's scans should be shown."""
        return position_id not in self._hidden

    def set_visible(self, position_id, visible):
        """Keep the change as a display preference."""
        if visible:
            self._hidden.discard(position_id)
        else:
            self._hidden.add(position_id)
        preferences = self._settings()
        preferences.setValue(self._key, sorted(self._hidden))
        preferences.sync()
