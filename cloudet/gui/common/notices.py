"""Present shared notices and hover help."""

from functools import partial

from PySide6.QtCore import QEvent, QRect, Qt
from PySide6.QtGui import QGuiApplication, QPalette
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QStyle, QToolButton, QToolTip, QVBoxLayout


ADD_SCANS_PROMPT = "No scans yet\nAdd scans in Mark."


class Notice(QLabel):
    """Keep a persistent explanation readable as its pane narrows."""

    _roles = {"information": "", "caution": "cautionNotice", "problem": "problemNotice", "card": "card", "muted": "muted"}

    def __init__(self, text="", *, role="information"):
        super().__init__(text, objectName=self._roles[role], wordWrap=True, textFormat=Qt.PlainText)

    def set_notice(self, text, *, details="", role=None):
        """Show an explanation while its underlying condition still holds."""
        if role is not None and self.objectName() != self._roles[role]:
            self.setObjectName(self._roles[role])
            self.style().unpolish(self)
            self.style().polish(self)
        self.setText(text)
        self.setToolTip(details)
        self.setVisible(bool(text))


class PrerequisiteNotice(QFrame):
    """Show a centered prerequisite and the action that can resolve it."""

    def __init__(self, buttons):
        super().__init__(objectName="card", autoFillBackground=True)
        layout = QVBoxLayout(self)
        layout.addStretch()
        self.title = QLabel(objectName="sectionTitle", textFormat=Qt.PlainText)
        layout.addWidget(self.title)
        self.detail = QLabel(objectName="viewportPromptDetail", alignment=Qt.AlignCenter,
                             textFormat=Qt.PlainText, wordWrap=True)
        layout.addWidget(self.detail)
        self.buttons = tuple(buttons)
        for button in self.buttons:
            button.setMinimumSize(button.sizeHint())
            layout.addWidget(button, 0, Qt.AlignHCenter)
        layout.addStretch()
        self.hide()

    def show_message(self, message="", action=None, *, empty_scene=False):
        """Display a title, optional detail and at most one action."""
        self._present_on_canvas(empty_scene)
        title, _, detail = message.partition("\n")
        self.title.setText(title)
        self.title.setVisible(bool(title))
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        for button in self.buttons:
            button.setVisible(button is action)
        self.setVisible(bool(message))

    def _present_on_canvas(self, empty_scene):
        """Fill an empty view and keep guidance over active geometry compact."""
        role = "emptyScenePrompt" if empty_scene else "card"
        if self.objectName() == role:
            return
        self.setObjectName(role)
        policy = QSizePolicy.Expanding if empty_scene else QSizePolicy.Preferred
        self.setSizePolicy(policy, policy)
        self.title.setAlignment(Qt.AlignCenter if empty_scene else Qt.AlignLeft | Qt.AlignVCenter)
        for widget in (self, self.title, self.detail, *self.buttons):
            widget.style().unpolish(widget)
            widget.style().polish(widget)


class StatusNotices:
    """Put current project notices beside the status line only while they exist."""

    def __init__(self, bar):
        self.bar = bar
        self.widgets = {}

    def set_notice_text(self, key, text, *, details=""):
        """Display a persistent explanation in the status bar."""
        notice = self._status_widget(key, bool(text), self._make_status_label)
        if notice is not None:
            notice.set_notice(text, details=details)

    def set_notice_action(self, key, action):
        """Display a persistent notice with an action for inspecting it."""
        button = self._status_widget(key, action is not None, QToolButton)
        if button is not None:
            button.setDefaultAction(action)

    def _status_widget(self, key, show, make):
        widget = self.widgets.get(key)
        if show:
            if widget is None:
                widget = self.widgets[key] = make()
                self.bar.addPermanentWidget(widget)
            return widget
        if widget is not None:
            del self.widgets[key]
            self.bar.removeWidget(widget)
            widget.deleteLater()
        return None

    @staticmethod
    def _make_status_label():
        notice = Notice()
        notice.setWordWrap(False)
        return notice


_DISMISS_EVENTS = {
    QEvent.Hide, QEvent.Leave, QEvent.Move, QEvent.Resize, QEvent.Wheel,
    QEvent.MouseButtonPress, QEvent.WindowDeactivate,
}


class AnchoredHelp:
    """Place one shared tooltip beside the widget, heading or cell it describes."""

    def __init__(self, parent):
        self._label = QLabel(parent, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self._label.setObjectName("anchoredHelp")
        self._label.setFrameShape(QFrame.Box)
        self._label.setBackgroundRole(QPalette.ToolTipBase)
        self._label.setForegroundRole(QPalette.ToolTipText)
        self._label.setAutoFillBackground(True)
        self._label.setPalette(QToolTip.palette())
        self._label.setFont(QToolTip.font())
        self._label.setMargin(1 + self._label.style().pixelMetric(QStyle.PM_ToolTipLabelFrameWidth))
        self._label.setTextFormat(Qt.PlainText)
        self._label.setAttribute(Qt.WA_ShowWithoutActivating)
        self._label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._sources = {}
        self._anchor = None

    def watch_button(self, button):
        """Use the button's existing help and prefer the side away from its pane."""
        self._observe_help(button, lambda _position: (button.rect(), button.toolTip(), ()), left=True)

    def watch_column(self, view, title):
        """Read a visible column's heading and cell help from its current model."""
        viewport = view.viewport()
        model = view.model()
        self._observe_help(view.header().viewport(), partial(_header_help, view.header(), title), left=False)
        self._observe_help(viewport, partial(_cell_help, view, title), left=False)
        view.horizontalScrollBar().valueChanged.connect(self.dismiss_help)
        view.verticalScrollBar().valueChanged.connect(self.dismiss_help)
        view.header().sectionResized.connect(self.dismiss_help)
        view.header().sectionMoved.connect(self.dismiss_help)
        model.modelReset.connect(self.dismiss_help)
        model.layoutChanged.connect(self.dismiss_help)
        dismiss_cell_help = partial(self._dismiss_help_from, viewport)
        view.expanded.connect(dismiss_cell_help)
        view.collapsed.connect(dismiss_cell_help)
        model.rowsInserted.connect(dismiss_cell_help)
        model.rowsRemoved.connect(dismiss_cell_help)
        model.rowsMoved.connect(dismiss_cell_help)
        model.dataChanged.connect(dismiss_cell_help)

    def _dismiss_help_from(self, widget, *_signal_args):
        if self._anchor is not None and self._anchor[0] is widget:
            self.dismiss_help()

    def _observe_help(self, widget, source, *, left):
        self._sources[widget] = source, left
        widget.setMouseTracking(True)

    def handle_help_event(self, watched, event):
        """Use Qt's hover trigger and dismiss when its rectangle ceases to apply."""
        kind = event.type()
        if kind == QEvent.ToolTip and watched in self._sources:
            source, left = self._sources[watched]
            target = source(event.pos())
            if target is not None:
                rect, text, protected = target
                if self._show_help(watched, rect, text, protected, left=left):
                    event.accept()
                    return True
                if protected:
                    # The native tooltip does not know which checkboxes must stay visible.
                    self.dismiss_help()
                    QToolTip.hideText()
                    event.accept()
                    return True
        if self._anchor is not None:
            widget, rect = self._anchor
            if (kind == QEvent.WindowDeactivate or watched is widget and
                    (kind in _DISMISS_EVENTS or kind == QEvent.MouseMove and not rect.contains(event.position().toPoint()))):
                self.dismiss_help()
        return False

    def _show_help(self, widget, rect, text, protected, *, left):
        if not text or rect.isEmpty():
            return False
        anchor = QRect(widget.mapToGlobal(rect.topLeft()), rect.size())
        screen = QGuiApplication.screenAt(anchor.center()) or widget.screen()
        if screen is None:
            return False
        available = screen.availableGeometry()
        anchor = anchor.intersected(available)
        if anchor.isEmpty():
            return False
        obstacles = [QRect(widget.mapToGlobal(item.topLeft()), item.size()).intersected(available)
                     for item in protected]
        obstacles = [item for item in obstacles if not item.isEmpty()]
        self._label.setText(text)
        self._label.setWordWrap(False)
        geometry = self._help_geometry(anchor, available, obstacles, left=left)
        if geometry is None:
            return False
        QToolTip.hideText()
        self._label.setGeometry(geometry)
        self._anchor = widget, rect
        self._label.show()
        return True

    def _help_geometry(self, anchor, available, obstacles, *, left):
        natural = self._label.sizeHint()
        room_left, room_right = _help_side_widths(anchor, available, obstacles)
        preferred = room_left if left else room_right
        if preferred < natural.width() and preferred < max(room_left, room_right):
            left = room_left > room_right
        room = room_left if left else room_right
        if room > self._label.margin() * 2 + 2:
            width, height = self._size_for_width(natural, room)
            fits_words = not obstacles or width >= self._label.minimumSizeHint().width()
            if fits_words and 0 < height <= available.height():
                x = anchor.left() - width if left else anchor.right() + 1
                y = min(max(anchor.center().y() - height // 2, available.top()), available.bottom() - height + 1)
                candidate = QRect(x, y, width, height)
                if not any(candidate.intersects(item) for item in obstacles):
                    return candidate
        if obstacles:
            width, height = self._size_for_width(natural, available.width())
            if height > 0 and width >= self._label.minimumSizeHint().width():
                x = min(max(anchor.center().x() - width // 2, available.left()), available.right() - width + 1)
                for y in (anchor.bottom() + 1, anchor.top() - height):
                    candidate = QRect(x, y, width, height)
                    if available.contains(candidate) and not any(candidate.intersects(item) for item in obstacles):
                        return candidate
        return None

    def _size_for_width(self, natural, available_width):
        width = min(natural.width(), available_width)
        self._label.setWordWrap(width < natural.width())
        height = self._label.heightForWidth(width) if self._label.wordWrap() else natural.height()
        return width, height

    def dismiss_help(self):
        """Hide the explanation when its owner or geometry changes."""
        self._anchor = None
        self._label.hide()


def _help_side_widths(anchor, available, obstacles):
    left = anchor.left() - available.left()
    right = available.right() - anchor.right()
    for item in obstacles:
        if item.left() < anchor.left():
            left = min(left, max(0, anchor.left() - item.right() - 1))
        if item.right() > anchor.right():
            right = min(right, max(0, item.left() - anchor.right() - 1))
    return left, right


def _header_help(header, title, position):
    section = header.logicalIndexAt(position)
    model = header.model()
    if section < 0 or model.headerData(section, Qt.Horizontal) != title:
        return None
    rect = QRect(header.sectionViewportPosition(section), 0, header.sectionSize(section), header.height())
    return rect.intersected(header.viewport().rect()), model.headerData(section, Qt.Horizontal, Qt.ToolTipRole), ()


def _cell_help(view, title, position):
    index = view.indexAt(position)
    if not index.isValid() or view.model().headerData(index.column(), Qt.Horizontal) != title:
        return None
    viewport = view.viewport().rect()
    checks = []
    for column in range(view.model().columnCount(index.parent())):
        if column == index.column() or view.isColumnHidden(column):
            continue
        cell = index.siblingAtColumn(column)
        if cell.data(Qt.CheckStateRole) is not None:
            visible = view.visualRect(cell).intersected(viewport)
            if not visible.isEmpty():
                checks.append(visible)
    return view.visualRect(index).intersected(viewport), index.data(Qt.ToolTipRole), checks
