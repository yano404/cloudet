"""The new window's panes as docks with a title (layout design, Register's "overall make-up", 12-02 noon): closed,
tabbed together, resized, floated outside the window (12-03: another display too); opened again from the View menu;
Reset layout puts them back, floating ones included, as the layout design has them. A floating dock saved off every
screen now (a display taken away) comes back into the window; floating docks close with the window. Each workspace remembers its layout (Register's docks are
shown in Register only). A dock showing something that is no longer the current selection says so in its title
and is greyed (an old display never passes for the current one).

The layout is kept in the user's settings (``layout_settings``; the tests point it at a file of their own)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QTabBar, QToolTip, QWidget

__all__ = ["LAYOUT_VERSION", "DockSet", "layout_settings"]

LAYOUT_VERSION = 1  # raise when the docks change: a layout saved for other docks is not restored
ORG, APP = "cloudet", "cloudet-new-window"
KEY = "layout/{workspace}"


def layout_settings() -> QSettings:
    return QSettings(ORG, APP)


class _PersistentDock(QDockWidget):
    """Keep a dock with a native view alive even if its floating window receives Close."""

    def closeEvent(self, event):  # noqa: N802 (Qt)
        event.ignore()


class _DockTabHelp(QObject):
    def __init__(self, owner):
        super().__init__(owner.win)
        self.owner = owner
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if (event.type() == QEvent.ToolTip and isinstance(watched, QTabBar)
                and self.owner.win.isAncestorOf(watched)):
            index = watched.tabAt(event.pos())
            if index >= 0:
                title = watched.tabText(index)
                for dock in self.owner.docks.values():
                    if dock.windowTitle() == title and dock.toolTip():
                        QToolTip.showText(event.globalPos(), dock.toolTip(), watched, watched.tabRect(index))
                        return True
        return super().eventFilter(watched, event)


class DockSet:
    """The window's docks: ``add`` each (its name, title, content); ``arrange`` the layout design's layout;
    ``save`` / ``restore`` a workspace's; ``mark`` a dock current or not."""

    def __init__(self, win: QMainWindow):
        self.win = win
        self.docks: dict[str, QDockWidget] = {}
        self._tab_help = _DockTabHelp(self)
        self.layouts: dict[str, bytes] = {}
        win.setDockOptions(QMainWindow.AllowTabbedDocks | QMainWindow.AllowNestedDocks | QMainWindow.AnimatedDocks)
        for corner, area in ((Qt.TopLeftCorner, Qt.LeftDockWidgetArea), (Qt.BottomLeftCorner, Qt.LeftDockWidgetArea),
                             (Qt.TopRightCorner, Qt.RightDockWidgetArea),
                             (Qt.BottomRightCorner, Qt.RightDockWidgetArea)):
            win.setCorner(corner, area)

    def add(self, name: str, title: str, widget: QWidget, *, scroll: bool = True,
            workspace: str = "register", closable: bool = True) -> QDockWidget:
        """A dock ``name`` titled ``title`` holding ``widget`` — in a scroll area (``scroll``): a pane never
        widens or heightens the window beyond 1240×700, it scrolls."""
        d = (QDockWidget if closable else _PersistentDock)(title, self.win)
        d.setObjectName(f"n2_dock_{name}")  # saveState / restoreState
        features = QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        if closable:
            features |= QDockWidget.DockWidgetClosable
        d.setFeatures(features)
        d.setAllowedAreas(Qt.AllDockWidgetAreas)
        if scroll:
            from PySide6.QtWidgets import QFrame, QScrollArea

            area = QScrollArea()
            area.setWidget(widget)
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.NoFrame)
            area.setMinimumSize(60, 40)
            d.setWidget(area)
        else:
            d.setWidget(widget)
        self.contents = getattr(self, "contents", {})
        self.contents[name] = widget
        self.workspace_of = getattr(self, "workspace_of", {})
        self.workspace_of[name] = workspace  # a workspace's docks are shown in it only
        self.docks[name] = d
        self.win.addDockWidget(Qt.BottomDockWidgetArea, d)
        return d

    def arrange(self, layout: dict) -> None:
        """The layout design's layout: ``layout`` = {area: [names, the first raised]}, sizes {name: (w or None, h or
        None)}. Each dock of an area tabbed as it is added: never stacked (their minimum heights summed would
        grow the window, as the old window's Measure once did)."""
        areas = {"left": Qt.LeftDockWidgetArea, "right": Qt.RightDockWidgetArea, "top": Qt.TopDockWidgetArea,
                 "bottom": Qt.BottomDockWidgetArea}
        for area, names in layout["areas"].items():
            docks = [self.docks[n] for n in names]
            for k, d in enumerate(docks):
                d.setFloating(False)
                self.win.addDockWidget(areas[area], d)
                d.setVisible(True)
                if k:
                    self.win.tabifyDockWidget(docks[0], d)
            if docks:
                docks[0].raise_()
        self.apply_sizes(layout)

    def apply_sizes(self, layout: dict) -> None:
        """The layout's dock sizes (taken only once the window is shown: called again then)."""
        for name, (w, h) in layout.get("sizes", {}).items():
            if w:
                self.win.resizeDocks([self.docks[name]], [w], Qt.Horizontal)
            if h:
                self.win.resizeDocks([self.docks[name]], [h], Qt.Vertical)

    def show_all(self, on: bool) -> None:
        for d in self.docks.values():
            d.setVisible(on)

    def names_of(self, workspace: str) -> list[str]:
        return [n for n in self.docks if self.workspace_of.get(n, "register") == workspace]

    def show_workspace(self, workspace: str | None) -> None:
        """The docks of ``workspace`` shown (as its layout has them), every other one hidden."""
        for n, d in self.docks.items():
            if self.workspace_of.get(n, "register") != workspace:
                d.setVisible(False)

    def save(self, workspace: str) -> None:
        state = self.win.saveState(LAYOUT_VERSION)
        self.layouts[workspace] = state
        s = layout_settings()
        s.setValue(KEY.format(workspace=workspace), state)
        s.sync()

    def restore(self, workspace: str) -> bool:
        state = self.layouts.get(workspace)
        if state is None:
            state = layout_settings().value(KEY.format(workspace=workspace))
        ok = bool(state is not None and self.win.restoreState(state, LAYOUT_VERSION))
        if ok:
            self.bring_back_lost()
        return ok

    def bring_back_lost(self) -> None:
        """A floating dock whose place is on no screen now (a display taken away): docked into the window again."""
        from PySide6.QtGui import QGuiApplication

        screens = [s.availableGeometry() for s in QGuiApplication.screens()]
        for d in self.docks.values():
            if not d.isFloating():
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

    def forget(self, workspace: str) -> None:
        self.layouts.pop(workspace, None)
        s = layout_settings()
        s.remove(KEY.format(workspace=workspace))
        s.sync()

    def mark(self, name: str, what: str = "", *, current: bool = True) -> None:
        """Describe the pane on hover and gray out an earlier result."""
        dock = self.docks[name]
        note = {
            "review": "From the previous selection. Choose a face to update it.",
            "compare": "From the previous selection. Choose two solutions to update it.",
            "precheck": "From the previous inputs. Run Pre-check to update it.",
        }.get(name, "From the previous selection.")
        dock.setToolTip("\n".join(text for text in (what, "" if current else note) if text))
        self.contents[name].setEnabled(current)
        dock.setProperty("stale", not current)

    def raise_(self, name: str) -> None:
        """Dock ``name`` brought forward — in its own workspace only."""
        if getattr(self.win, "workspace", "register") != self.workspace_of.get(name, "register"):
            return
        d = self.docks[name]
        if not d.isVisible():
            d.setVisible(True)
        d.raise_()
