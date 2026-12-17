"""Manage the project window’s docks and tab help."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from PySide6.QtCore import QEvent, QObject, QSettings, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QDockWidget, QFrame, QMainWindow, QScrollArea, QTabBar, QToolTip

from .notices import AnchoredHelp, Notice

LAYOUT_VERSION = 3  # Version of the saved Qt state, independent of the set of pane names.
ORG, APP = "cloudet", "cloudet-new-window"


@dataclass(frozen=True)
class Pane:
    """A persistent dock name, title and default placement."""

    name: str
    title: str
    area: Qt.DockWidgetArea
    width: int | Callable[[int], int] | None = None
    height: int | float | None = None
    scroll: bool = True
    help: str = ""
    first_reveal_height: float | None = None


@dataclass(frozen=True)
class PaneLayout:
    """The native dock arrangement declared by one workspace."""

    workspace: str
    panes: tuple[Pane, ...]
    version: int = LAYOUT_VERSION
    split: tuple[str, str] | None = None
    tabify: bool = True
    width_groups: tuple[dict[str, int], ...] = ()


@dataclass(frozen=True)
class PaneReveal:
    """The state of a pane when a requested result was started."""

    name: str
    dismissals: int


def layout_settings() -> QSettings:
    """Open the persistent settings shared by the window layouts."""
    return QSettings(ORG, APP)


class _DockEvents(QObject):
    revealed = Signal(str)

    def __init__(self, owner):
        super().__init__(owner.window)
        self.owner = owner
        self.orientations = {}
        self.hover_help = None
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if self.hover_help is not None and self.hover_help.handle_help_event(watched, event):
            return True
        if event.type() == QEvent.Close and isinstance(watched, QDockWidget):
            self.owner._dock_closed(watched)
        if event.type() == QEvent.Resize and watched in self.orientations:
            _, update = self.orientations[watched]
            update()
        if (event.type() == QEvent.ToolTip and isinstance(watched, QTabBar)
                and self.owner.window.isAncestorOf(watched)):
            index = watched.tabAt(event.pos())
            if index >= 0:
                title = watched.tabText(index)
                for dock in self.owner.docks.values():
                    if dock.windowTitle() == title and dock.toolTip():
                        QToolTip.showText(event.globalPos(), dock.toolTip(), watched, watched.tabRect(index))
                        return True
        return super().eventFilter(watched, event)


    def bind_pane_shape(self, dock, content, arrange, dismiss):
        update = partial(self._arrange_orientation, dock, content, arrange)
        self.orientations[content] = dock, update

        def moved(_location):
            dismiss()
            update()

        dock.dockLocationChanged.connect(moved)
        dock.topLevelChanged.connect(moved)
        update()

    def forget_orientation(self, dock):
        """Release orientation callbacks and unattached content for a removed dock."""
        for content, (owner, _) in tuple(self.orientations.items()):
            if owner is dock:
                self.orientations.pop(content)
                if not dock.isAncestorOf(content):
                    content.deleteLater()

    @staticmethod
    def _arrange_orientation(dock, content, arrange):
        if dock.isFloating():
            horizontal = content.width() >= content.height()
        else:
            area = dock.parentWidget().dockWidgetArea(dock)
            horizontal = area not in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea)
        arrange(horizontal)


class DockSet:
    """Hold the window's docks and apply their layout and visibility."""

    def __init__(self, window: QMainWindow, layouts, *, settings=None):
        self.window = window
        self.settings = layout_settings if settings is None else settings
        self.contents = {}
        self.layouts = {layout.workspace: layout for layout in layouts}
        self.panes = {pane.name: pane for layout in layouts for pane in layout.panes}
        self.workspace_of = {pane.name: layout.workspace for layout in layouts for pane in layout.panes}
        self.docks: dict[str, QDockWidget] = {}
        self._dismissals: dict[str, int] = {}
        self._default_bottom_extent: dict[str, int] = {}
        self._widths_on_reveal = []
        self.diagnostic_notices = {}
        self._events = _DockEvents(self)
        window.setDockOptions(QMainWindow.AllowTabbedDocks | QMainWindow.AllowNestedDocks | QMainWindow.AnimatedDocks)

    def _default_corners(self):
        window = self.window
        for corner, area in ((Qt.TopLeftCorner, Qt.LeftDockWidgetArea), (Qt.BottomLeftCorner, Qt.LeftDockWidgetArea),
                             (Qt.TopRightCorner, Qt.RightDockWidgetArea),
                             (Qt.BottomRightCorner, Qt.RightDockWidgetArea)):
            window.setCorner(corner, area)

    def add(self, name, content) -> QDockWidget:
        """Place content in its declared dock, optionally building it with the dock as parent."""
        pane = self.panes[name]
        if name in self.docks:
            raise ValueError(f"pane {pane.title} is already mounted")
        dock = QDockWidget(pane.title, self.window)
        self.docks[name] = dock
        self._dismissals[name] = 0
        action = dock.toggleViewAction()
        action.triggered.connect(lambda: self._toggle_pane(name, action.isChecked()))
        dock.setToolTip(pane.help)
        dock.setObjectName(f"n2_dock_{name}")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable
        )
        dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        widget = content(dock) if callable(content) else content
        if pane.scroll:
            scroll = QScrollArea(dock)
            scroll.setWidget(widget)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setMinimumSize(60, 40)
            dock.setWidget(scroll)
        else:
            dock.setWidget(widget)
        self.contents[name] = widget
        dock.hide()
        self.window.addDockWidget(pane.area, dock)
        return dock

    @contextmanager
    def preparing_panes(self):
        """Forget panes added by a workspace that fails to build."""
        existing = set(self.docks)
        try:
            yield
        except BaseException:
            for name in self.docks.keys() - existing:
                dock = self.docks.pop(name)
                self.contents.pop(name, None)
                self._dismissals.pop(name, None)
                self._events.forget_orientation(dock)
                self.window.removeDockWidget(dock)
                dock.deleteLater()
            raise

    def _dock_closed(self, dock):
        name = next((name for name, widget in self.docks.items() if widget is dock), None)
        if name is not None:
            self._dismissals[name] += 1

    def _toggle_pane(self, name, visible):
        if visible:
            self._size_first_reveal(name)
            self._events.revealed.emit(name)
        else:
            self._dismissals[name] += 1

    def after_pane_reveal(self, callback):
        """Notify a listener when someone opens a pane through its visibility action."""
        self._events.revealed.connect(callback)

    def request_reveal(self, name):
        """Capture the visibility request associated with a newly started operation."""
        return PaneReveal(name, self._dismissals[name])

    def accepts_reveal(self, request):
        """Keep results from reopening a pane that was closed after the operation started."""
        return (self._dismissals[request.name] == request.dismissals
                or not self.docks[request.name].isHidden())

    def follow_orientation(self, dock, content, arrange, *, dismiss):
        """Follow the native dock's placement and close its popup when moved."""
        self._events.bind_pane_shape(dock, content, arrange, dismiss)

    def help_near_control(self):
        """Share hover help whose rectangle belongs to a control inside a dock."""
        if self._events.hover_help is None:
            self._events.hover_help = AnchoredHelp(self.window)
        return self._events.hover_help

    def arrange(self, layout: PaneLayout, *, available=None) -> None:
        """Put the docks in their default places, showing only available panes."""
        self._default_corners()
        first_in_area = {}
        for pane in layout.panes:
            dock = self.docks[pane.name]
            dock.setFloating(False)
            self.window.addDockWidget(pane.area, dock)
            dock.setVisible(available is None or pane.name in available)
            first = first_in_area.setdefault(pane.area, dock)
            if layout.tabify and first is not dock:
                self.window.tabifyDockWidget(first, dock)
        for first in first_in_area.values():
            first.raise_()
        if layout.split is not None:
            first, second = layout.split
            self.window.splitDockWidget(self.docks[first], self.docks[second], Qt.Horizontal)
        self.apply_sizes(layout)

    def apply_sizes(self, layout: PaneLayout) -> None:
        """Apply the default sizes after Qt has placed the workspace's docks."""
        for pane in layout.panes:
            dock = self.docks[pane.name]
            if pane.width is not None:
                width = pane.width(self.window.width()) if callable(pane.width) else pane.width
                self.window.resizeDocks([dock], [width], Qt.Horizontal)
            height = pane.height
            if isinstance(height, float):
                height = self._relative_height(height)
            if height is not None:
                self.window.resizeDocks([dock], [height], Qt.Vertical)
        self._default_bottom_extent.clear()
        self._widths_on_reveal = list(layout.width_groups)
        reveal_panes = [pane.name for pane in layout.panes if pane.first_reveal_height is not None]
        if reveal_panes:
            self.window.layout().activate()
            self._default_bottom_extent.update(dict.fromkeys(reveal_panes, self._bottom_extent()))

    def keep_restored_sizes(self):
        """Use the restored native geometry when showing a saved pane."""
        self._default_bottom_extent.clear()
        self._widths_on_reveal.clear()

    def _relative_height(self, fraction):
        top = self.window.centralWidget().geometry().top()
        bottom = self.window.statusBar().geometry().top()
        return round(fraction * (bottom - top if bottom > top else self.window.contentsRect().height()))

    def _bottom_extent(self):
        return self.window.statusBar().geometry().top() - self.window.centralWidget().geometry().bottom()

    def _size_first_reveal(self, name):
        default_extent = self._default_bottom_extent.pop(name, None)
        if default_extent is None:
            return
        dock = self.docks[name]
        if dock.isFloating() or self.window.dockWidgetArea(dock) != Qt.BottomDockWidgetArea:
            return
        if self._bottom_extent() == default_extent:
            height = self._relative_height(self.panes[name].first_reveal_height)
            self.window.resizeDocks([dock], [height], Qt.Vertical)

    def size_visible_default_splits(self):
        """Apply each default width group when all its docks are first visible."""
        if not self._widths_on_reveal:
            return
        self.window.layout().activate()
        for group in tuple(self._widths_on_reveal):
            docks = [self.docks[name] for name in group]
            if not all(dock.isVisible() and not dock.isFloating()
                       and self.window.dockWidgetArea(dock) == Qt.BottomDockWidgetArea
                       and not self.window.tabifiedDockWidgets(dock) for dock in docks):
                continue
            side_by_side = len({dock.geometry().x() for dock in docks}) == len(docks)
            if side_by_side:
                self.window.resizeDocks(docks, list(group.values()), Qt.Horizontal)
                self._widths_on_reveal.remove(group)

    def names_of(self, workspace: str) -> list[str]:
        """List the docks already built for a workspace."""
        return [n for n in self.docks if self.workspace_of[n] == workspace]

    def hide_other_workspaces(self, workspace: str) -> None:
        """Hide panes that belong to another workspace."""
        for n, d in self.docks.items():
            if self.workspace_of[n] != workspace:
                d.setVisible(False)

    def bring_back_lost(self, workspace=None) -> None:
        """A floating dock whose place is on no screen now (a display taken away): docked into the window again."""
        screens = [s.availableGeometry() for s in QGuiApplication.screens()]
        for name, d in self.docks.items():
            if (workspace is not None and self.workspace_of[name] != workspace) or not d.isFloating():
                continue
            g = d.frameGeometry()
            seen = any(g.intersected(s).width() >= 40 and g.intersected(s).height() >= 40 for s in screens)
            if not seen:
                d.setFloating(False)

    def close_floating(self) -> None:
        """The floating docks closed with the window (after its layout is saved: their places are kept)."""
        QApplication.instance().removeEventFilter(self._events)
        if self._events.hover_help is not None:
            self._events.hover_help.dismiss_help()
        for d in self.docks.values():
            if d.isFloating():
                d.hide()

    def show_diagnostics(self, diagnostics):
        """Present the freshness of each recorded diagnostic on its own pane."""
        for name in self.diagnostic_notices.keys() | diagnostics.keys():
            if name in self.docks:
                self._diagnostic_notice(name, diagnostics.get(name))

    def _diagnostic_notice(self, name, diagnostic):
        dock = self.docks[name]
        content = self.contents[name]
        text = diagnostic.stale_reason if diagnostic is not None else ""
        notice = self.diagnostic_notices.get(name)
        if text and notice is None:
            notice = self.diagnostic_notices[name] = Notice(role="caution")
            content.layout().insertWidget(0, notice)
        if notice is not None:
            notice.set_notice(text)
        title = diagnostic.description if diagnostic is not None else self.panes[name].help
        dock.setToolTip("\n".join(filter(None, (title, text))))
        content.setEnabled(not text)
        dock.setProperty("stale", bool(text))

    def raise_(self, name: str) -> None:
        """Dock ``name`` brought forward — in its own workspace only."""
        if self.window.workspace != self.workspace_of[name]:
            return
        dock = self.docks[name]
        if not dock.isVisible():
            dock.setVisible(True)
        dock.raise_()
        self._size_first_reveal(name)
