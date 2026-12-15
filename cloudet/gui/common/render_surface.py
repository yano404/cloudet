"""Mount embedded VTK views with local error handling and visibility control."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QGuiApplication, QPlatformSurfaceEvent
from PySide6.QtWidgets import QLabel
from vtkmodules import vtkRenderingOpenGL2
from vtkmodules.vtkCommonCore import vtkVersion
from vtkmodules.vtkRenderingCore import vtkRenderWindow

from .errors import report_exception

__all__ = ["cocoa_offscreen_window_type", "create_render_view", "mount_render_view"]

try:
    from pyvistaqt import QtInteractor
except Exception as error:
    # Backend setup also raises configuration errors. Keep the reason without
    # holding a traceback or relying on the backend exception's constructor.
    if isinstance(error, ImportError):
        failure_type = ImportError
    elif isinstance(error, OSError):
        failure_type = OSError
    else:
        failure_type = RuntimeError
    _interactor_problem = failure_type, str(error)
else:
    _interactor_problem = None


def cocoa_offscreen_window_type():
    """Return the Cocoa backend if it can omit the hidden NSView and NSWindow."""
    # Older versions create the window and view even with their connection disabled.
    version = vtkVersion.GetVTKMajorVersion(), vtkVersion.GetVTKMinorVersion()
    if version < (9, 3):
        return None
    return getattr(vtkRenderingOpenGL2, "vtkCocoaRenderWindow", None)


def create_render_view(parent, **options):
    """Create a canvas whose drawing stops before its VTK surface is released."""
    if _interactor_problem is not None:
        error_type, reason = _interactor_problem
        raise error_type(reason)

    class RenderView(QtInteractor):
        """Keep toolkit callbacks within the canvas's drawable lifetime."""

        def __init__(self, *args, **kwargs):
            self._closing_canvas = False
            self._visibility = None
            super().__init__(*args, **kwargs)
            self._visibility = _RenderVisibility(self)

        def render(self):
            """Queue a render on the Qt thread while the canvas is drawable."""
            # Qt delivers to the canvas thread without PyVistaQt's extra Darwin emitter thread.
            if self._can_draw():
                self.render_signal.emit()

        def _can_draw(self):
            return not self._closing_canvas and (self._visibility is None or self._visibility.ready)

        def paintEvent(self, event):  # noqa: N802 (Qt)
            """Forward a Qt paint event only while the surface is drawable."""
            if self._can_draw():
                super().paintEvent(event)

        def resizeEvent(self, event):  # noqa: N802 (Qt)
            """Resize the interactor while its resources are still attached."""
            if not self._closing_canvas:
                super().resizeEvent(event)

        def CreateTimer(self, caller, event):  # noqa: N802 (VTK)
            """Allow VTK interaction timers to start before shutdown."""
            if not self._closing_canvas:
                super().CreateTimer(caller, event)

        def TimerEvent(self):  # noqa: N802 (VTK)
            """Forward queued interaction events only while drawing is possible."""
            if self._can_draw():
                super().TimerEvent()

        def CursorChangedEvent(self, caller, event):  # noqa: N802 (VTK)
            """Allow cursor updates while the interactor is still attached."""
            if not self._closing_canvas:
                super().CursorChangedEvent(caller, event)

        def ShowCursor(self):  # noqa: N802 (VTK)
            """Apply a deferred cursor update only to a drawable surface."""
            # VTK defers cursor updates until after the observer has returned.
            if self._can_draw():
                super().ShowCursor()

        def close(self):
            """Disable callbacks before releasing the interactor's resources."""
            if self._closing_canvas:
                return
            self._closing_canvas = True
            self.DestroyTimer(None, None)
            if self._visibility is not None:
                self._visibility.stop()
                self.setUpdatesEnabled(False)
                self.render_signal.disconnect()
            super().close()

        def Finalize(self):  # noqa: N802 (VTK)
            """Share the close path when the render window finalizes first."""
            # QVTK's close event may arrive after BasePlotter has finalized the same window.
            if not self._closing_canvas:
                self.close()

    if QGuiApplication.platformName() not in ("offscreen", "minimal"):
        return RenderView(parent, **options)

    return _create_offscreen_view(RenderView, parent, **options)


def _create_offscreen_view(view_type, parent, **options):
    """Build the offscreen canvas without asking Qt to create native ancestors."""
    cocoa_window_type = cocoa_offscreen_window_type()
    render_window_type = cocoa_window_type or vtkRenderWindow

    class OffscreenView(view_type):
        def setAttribute(self, attribute, on=True):  # noqa: N802 (Qt)
            """Allow QWidget attributes except direct painting on a native window."""
            if attribute != Qt.WA_PaintOnScreen:
                super().setAttribute(attribute, on)

        def winId(self):  # noqa: N802 (Qt)
            """Supply a null handle to the offscreen interactor."""
            # QVTK needs an ID only to attach to the native widget. Calling
            # QWidget.winId here forces native ancestors that Qt offscreen
            # cannot reliably reparent when the dock floats.
            return 0

    class OffscreenWindow(render_window_type):
        def SetWindowInfo(self, _info):  # noqa: N802 (VTK)
            """Keep this render window unattached to a Qt native surface."""
            pass

    window = OffscreenWindow()
    window.SetOffScreenRendering(1)
    if cocoa_window_type is not None:
        # Qt offscreen has no NSView. An extra hidden Cocoa window would own a drawable
        # that survives VTK finalization when there is no Cocoa event loop to release it.
        window.SetConnectContextToNSView(False)
    view = OffscreenView(parent, rw=window, **options)
    # QVTK also requests its own native device context during construction.
    # Drop the native widget flag before attaching the view to a Qt layout.
    view.setWindowFlags(Qt.Widget)
    view.setAttribute(Qt.WA_NativeWindow, False)
    return view


class _RenderVisibility(QObject):
    """Suspend drawing during hiding and native surface replacement."""

    def __init__(self, plotter):
        super().__init__(plotter)
        self.plotter = plotter
        self._surface = CocoaSurfaceBinding(plotter) if QGuiApplication.platformName() == "cocoa" else None
        self.ready = False
        # Scene updates request a render. On macOS PyVistaQt delivers these
        # through a queued signal, including requests made just before Hide.
        self.auto_update = plotter.render_timer.isActive()
        self._set_visible(plotter.isVisible())
        plotter.installEventFilter(self)

    def stop(self):
        """Disconnect visibility events and stop rendering before teardown."""
        self.plotter.removeEventFilter(self)
        self._set_visible(False)

    def _set_visible(self, visible: bool) -> None:
        self.ready = visible
        if self.auto_update:
            if visible:
                self.plotter.render_timer.start()
            else:
                self.plotter.render_timer.stop()
        self.plotter.suppress_rendering = not visible
        if self.plotter.iren is not None:
            self.plotter.iren.interactor.SetEnableRender(visible)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt)
        """Track when Qt can display this surface, preserving normal event delivery."""
        kind = event.type()
        if kind == QEvent.Hide or (kind == QEvent.PlatformSurface and
                                  event.surfaceEventType() == QPlatformSurfaceEvent.SurfaceAboutToBeDestroyed):
            self._set_visible(False)
        elif kind == QEvent.Show or (self._surface is not None and kind in (QEvent.WinIdChange, QEvent.PlatformSurface)):
            self._set_visible(False)
            if self.plotter.isVisible() and (self._surface is None or self._surface.bind()):
                self._set_visible(True)
                self.plotter.update()
        return False


class CocoaSurfaceBinding:
    """Keep VTK attached to the canvas's current NSView across native window changes."""

    def __init__(self, plotter):
        self.plotter = plotter
        self.identity = plotter.internalWinId()

    def bind(self):
        """Rebind only after Qt has a native surface, while drawing is disabled."""
        identity = self.plotter.internalWinId()
        if not identity:
            return False
        if identity != self.identity:
            render_window = self.plotter.GetRenderWindow()
            render_window.Finalize()
            render_window.SetWindowInfo(str(identity))
            self.identity = identity
        return True


def mount_render_view(parent, layout, configure, *, name, **options):
    """Add the configured canvas, or explain locally why it could not be built."""
    plotter = None
    try:
        plotter = create_render_view(parent, **options)
        layout.addWidget(plotter, 1)
        plotter.set_background("white")
        configure(plotter)
        return plotter
    except Exception as error:
        if not isinstance(error, (ImportError, OSError)):
            report_exception(error, f"{name} initialization")
        if plotter is not None:
            layout.removeWidget(plotter)
            try:
                plotter.close()
            except Exception as cleanup_error:
                report_exception(cleanup_error, f"{name} cleanup")
            finally:
                plotter.deleteLater()
        reason = QLabel(f"3D view not available: {error}")
        reason.setWordWrap(True)
        layout.addWidget(reason, 1)
        return None
