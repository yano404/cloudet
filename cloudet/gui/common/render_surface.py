"""Keep embedded VTK views from rendering when Qt has hidden their native surface."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QGuiApplication

__all__ = ["make_embedded_vtk_view", "render_while_visible"]


def make_embedded_vtk_view(parent, **options):
    """An offscreen widget can move between docks without a native Qt window."""
    from .qt_helpers import make_vtk_view

    if QGuiApplication.platformName() not in ("offscreen", "minimal"):
        return make_vtk_view(parent, **options)

    from pyvistaqt import QtInteractor
    from vtkmodules.vtkRenderingCore import vtkRenderWindow

    class OffscreenView(QtInteractor):
        def setAttribute(self, attribute, on=True):  # noqa: N802 (Qt)
            if attribute != Qt.WA_PaintOnScreen:
                super().setAttribute(attribute, on)

        def winId(self):  # noqa: N802 (Qt)
            # QVTK needs an ID only to attach to the native widget. Calling
            # QWidget.winId here forces native ancestors that Qt offscreen
            # cannot reliably reparent when the dock floats.
            return 0

    class OffscreenWindow(vtkRenderWindow):
        def SetWindowInfo(self, _info):  # noqa: N802 (VTK)
            pass

    window = OffscreenWindow()
    window.SetOffScreenRendering(1)
    view = OffscreenView(parent, rw=window, **options)
    # QVTK also requests its own native device context during construction.
    # Drop the native widget flag before attaching the view to a Qt layout.
    view.setWindowFlags(Qt.Widget)
    view.setAttribute(Qt.WA_NativeWindow, False)
    return view


class _RenderVisibility(QObject):
    def __init__(self, plotter):
        super().__init__(plotter)
        self.plotter = plotter
        # Scene updates request a render. On macOS PyVistaQt delivers these
        # through a queued signal, including requests made just before Hide.
        self.auto_update = plotter.render_timer.isActive()
        self._set_visible(plotter.isVisible())
        plotter.installEventFilter(self)

    def _set_visible(self, visible: bool) -> None:
        if self.auto_update:
            if visible:
                self.plotter.render_timer.start()
            else:
                self.plotter.render_timer.stop()
        self.plotter.suppress_rendering = not visible
        if self.plotter.iren is not None:
            self.plotter.iren.interactor.SetEnableRender(visible)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt)
        if event.type() == QEvent.Hide:
            self._set_visible(False)
        elif event.type() == QEvent.Show:
            self._set_visible(True)
            self.plotter.update()
        return False


def render_while_visible(plotter) -> None:
    _RenderVisibility(plotter)
