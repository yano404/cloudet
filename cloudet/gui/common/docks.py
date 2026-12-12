"""Manage the project window’s docks and tab help."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QDockWidget, QFrame, QMainWindow, QScrollArea, QTabBar, QToolTip, QWidget

__all__ = ["LAYOUT_VERSION", "DockSet", "layout_settings"]

PRECHECK_STALE = "From the previous inputs. Run Pre-check to update it."

LAYOUT_VERSION = 3  # raise when the docks change: a layout saved for other docks is not restored
ORG, APP = "cloudet", "cloudet-new-window"


def layout_settings() -> QSettings:
    """Open the persistent settings shared by the window layouts."""
    return QSettings(ORG, APP)


class _DockTabHelp(QObject):
    def __init__(self, owner):
        super().__init__(owner.window)
        self.owner = owner
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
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


class DockSet:
    """Hold the window's docks and apply their layout and visibility."""

    def __init__(self, window: QMainWindow, *, settings=None):
        self.window = window
        self.settings = layout_settings if settings is None else settings
        self.contents = {}
        self.workspace_of = {}
        self.required = set()
        self.docks: dict[str, QDockWidget] = {}
        self._tab_help = _DockTabHelp(self)
        window.setDockOptions(QMainWindow.AllowTabbedDocks | QMainWindow.AllowNestedDocks | QMainWindow.AnimatedDocks)

    def _default_corners(self):
        window = self.window
        for corner, area in ((Qt.TopLeftCorner, Qt.LeftDockWidgetArea), (Qt.BottomLeftCorner, Qt.LeftDockWidgetArea),
                             (Qt.TopRightCorner, Qt.RightDockWidgetArea),
                             (Qt.BottomRightCorner, Qt.RightDockWidgetArea)):
            window.setCorner(corner, area)

    def add(self, name: str, title: str, widget: QWidget, *, scroll: bool = True,
            workspace: str = "register") -> QDockWidget:
        """A dock ``name`` titled ``title`` holding ``widget`` — in a scroll area (``scroll``): a pane never
        widens or heightens the window beyond 1240×700, it scrolls."""
        d = QDockWidget(title, self.window)
        if scroll:
            area = QScrollArea()
            area.setWidget(widget)
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.NoFrame)
            area.setMinimumSize(60, 40)
            d.setWidget(area)
        else:
            d.setWidget(widget)
        self.contents[name] = widget
        self.attach(name, d, workspace=workspace)
        return d

    def attach(self, name, dock, *, workspace, required=False):
        """Put a workspace's pane under the project window's dock management."""
        dock.setObjectName(f"n2_dock_{name}")
        dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable
        )
        dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self.contents.setdefault(name, dock.widget())
        self.workspace_of[name] = workspace
        self.docks[name] = dock
        if required:
            self.required.add(name)
        dock.hide()
        self.window.addDockWidget(Qt.BottomDockWidgetArea, dock)

    def arrange(self, layout: dict) -> None:
        """Tab the docks on each side and show the first pane in each group."""
        self._default_corners()
        areas = {"left": Qt.LeftDockWidgetArea, "right": Qt.RightDockWidgetArea, "top": Qt.TopDockWidgetArea,
                 "bottom": Qt.BottomDockWidgetArea}
        splits = layout.get("splits", ())
        split_names = {second for _, second, _ in splits}
        tab_groups = layout.get("tabs")
        for area, names in layout["areas"].items():
            docks = [self.docks[n] for n in names]
            for k, d in enumerate(docks):
                d.setFloating(False)
                self.window.addDockWidget(areas[area], d)
                d.setVisible(True)
                if tab_groups is None and k and names[k] not in split_names:
                    self.window.tabifyDockWidget(docks[0], d)
            if docks:
                docks[0].raise_()
        for first, second, direction in splits:
            self.window.splitDockWidget(self.docks[first], self.docks[second], direction)
        for first, *others in tab_groups or ():
            for other in others:
                self.window.tabifyDockWidget(self.docks[first], self.docks[other])
            self.docks[first].raise_()
        self.apply_sizes(layout)

    def apply_sizes(self, layout: dict) -> None:
        """The layout's dock sizes (taken only once the window is shown: called again then)."""
        for name, (w, h) in layout.get("sizes", {}).items():
            if w:
                self.window.resizeDocks([self.docks[name]], [w], Qt.Horizontal)
            if h:
                if isinstance(h, float):
                    top = self.window.centralWidget().geometry().top()
                    bottom = self.window.statusBar().geometry().top()
                    height = bottom - top if bottom > top else self.window.contentsRect().height()
                    h = round(h * height)
                self.window.resizeDocks([self.docks[name]], [h], Qt.Vertical)

    def expand_visible_splits(self, groups):
        """Give a newly exposed horizontal split room if Qt has collapsed one pane."""
        self.window.layout().activate()
        for group in groups:
            docks = [self.docks[name] for name in group]
            if not all(dock.isVisible() and not dock.isFloating()
                       and self.window.dockWidgetArea(dock) == Qt.BottomDockWidgetArea
                       and not self.window.tabifiedDockWidgets(dock) for dock in docks):
                continue
            side_by_side = len({dock.geometry().x() for dock in docks}) == len(docks)
            collapsed = any(dock.width() <= dock.minimumSizeHint().width() for dock in docks)
            if side_by_side and collapsed:
                self.window.resizeDocks(docks, list(group.values()), Qt.Horizontal)

    def names_of(self, workspace: str) -> list[str]:
        return [n for n in self.docks if self.workspace_of.get(n, "register") == workspace]

    def hide_other_workspaces(self, workspace: str) -> None:
        """Hide panes that belong to another workspace."""
        for n, d in self.docks.items():
            if self.workspace_of.get(n, "register") != workspace:
                d.setVisible(False)

    def show_required(self, workspace):
        """Reopen the required panes when a workspace or its content is opened."""
        for name in self.names_of(workspace):
            if name in self.required and self.docks[name].isHidden():
                self.docks[name].show()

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
        QApplication.instance().removeEventFilter(self._tab_help)
        for d in self.docks.values():
            if d.isFloating():
                d.hide()

    def mark(self, name: str, what: str = "", *, current: bool = True) -> None:
        """Describe the pane on hover and gray out an earlier result."""
        dock = self.docks[name]
        note = {
            "review": "From the previous selection. Choose a face to update it.",
            "compare": "From the previous selection. Choose two solutions to update it.",
            "precheck": PRECHECK_STALE,
        }.get(name, "From the previous selection.")
        dock.setToolTip("\n".join(text for text in (what, "" if current else note) if text))
        self.contents[name].setEnabled(current)
        dock.setProperty("stale", not current)

    def raise_(self, name: str) -> None:
        """Dock ``name`` brought forward — in its own workspace only."""
        if getattr(self.window, "workspace", "register") != self.workspace_of.get(name, "register"):
            return
        d = self.docks[name]
        if not d.isVisible():
            d.setVisible(True)
        d.raise_()
