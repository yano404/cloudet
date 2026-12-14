"""Present one measured face in the common Review view."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cloudet.gui.common.review_view import ReviewView
from cloudet.gui.common.scene_content import PHOTO_MARK_COLOUR


NEUTRAL_SOURCE = "#555f6e"  # Scan colours are reserved for the source chosen in Review.


class FaceReview(QWidget):
    """Show scan and photo sources with the same plots used in Register."""

    selection_changed = Signal(object, object)

    def __init__(self, window, actions):
        super().__init__(window)
        self.window = window
        self.actions = actions
        self._selection = ()
        self._face = None
        self._projection = None
        self.view = None
        self.contents = QVBoxLayout(self)
        self.heading = QLabel("Choose a face to compare its measured sources.")
        self.heading.setTextFormat(Qt.PlainText)
        self.contents.addWidget(self.heading)

    def _mount(self):
        window = self.window
        self.view = ReviewView(
            window.guard, self._colour, lambda: window.preferences.view.base_point_size, lambda: None,
            own_canvas=window.lifetime.views.callback, actions=self.commands, focus_changed=self.choose, strip=True,
            preferences=window.preferences,
        )
        self.contents.addWidget(self.view.widget, 1)

    def present(self, title, identity, projection):
        """Show the prepared source comparison for the selected face."""
        if projection is None:
            self.clear()
            return
        if self._face != identity:
            self._selection = ()
        self._face = identity
        self._projection = projection
        if self.view is None:
            self._mount()
        self.heading.setText(title)
        self.heading.hide()
        key = projection.key_for(*self._selection)
        if key is None:
            self._selection = ()
        self.view.show(projection.surface, focus=key)
        self.selection_changed.emit(*self.highlighted())

    def clear(self, message="Choose a face to compare its measured sources."):
        """Remove stale drawings while retaining the chosen row for this face."""
        self.heading.setText(message)
        self.heading.show()
        self._projection = None
        if self.view is not None:
            self.view.clear()

    def commands(self, key):
        """Return the available context commands for one legend row."""
        projection = self._projection
        if projection is None or key not in projection.choices:
            return ()
        visible = self.view.data.only == key
        style = "Show all sources" if visible else "Show only this"
        return (*self.actions(projection.choices[key]), (style, lambda: self.view.show_only(key)))

    @property
    def legend(self):
        """Return the shared legend while this face has a comparison."""
        return self.view.legend_list if self._projection is not None and self.view is not None else None

    def choose(self, key):
        """Publish the selected row's source or photo point to the main view."""
        selected = self._projection.choices.get(key) if self._projection is not None else None
        self._selection = selected.identities if selected is not None else ()
        self.selection_changed.emit(*self.highlighted())

    def focus_scan(self, scan):
        """Highlight the contribution named by a selected Inspect finding."""
        if self.legend is None:
            return
        key = next((key for key, choice in self._projection.choices.items()
                    if choice.source is not None and choice.source.scan == scan), None)
        if key is not None and self.view.data.focus != key:
            self.view.choose(key)

    def highlighted(self):
        """Return the source and optional photogrammetry point selected in Review."""
        projection = self._projection
        selected = projection.choices.get(projection.key_for(*self._selection)) if projection is not None else None
        return (None, None) if selected is None else (selected.source, selected.point)

    def _colour(self, key):
        choice = self._projection.choices[key]
        if choice.point is not None:
            return PHOTO_MARK_COLOUR
        if self.view is not None and self.view.data.focus == key:
            return self.window.placed_view.colour(choice.source.scan)
        return NEUTRAL_SOURCE
