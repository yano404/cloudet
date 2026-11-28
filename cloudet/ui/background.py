"""Run a real Qt window without taking the user's focus (tests and screenshots on macOS).

With ``CLOUDET_BACKGROUND=1`` a cloudet process never comes to the front: the windows open, VTK
renders into them and they can be grabbed, while the user keeps typing in another application.

- Before the QApplication: ``QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM=1``, so Qt does not
  turn the (unbundled) Python process into a foreground application.
- After it: the application's activation policy is set to *accessory* (no Dock icon, never activated
  on its own), and every top-level window is shown without activating (``WA_ShowWithoutActivating``).

Elsewhere (Linux, Windows) and without the variable this does nothing.
"""

from __future__ import annotations

import os
import sys

ENV = "CLOUDET_BACKGROUND"
_ACCESSORY = 1  # NSApplicationActivationPolicyAccessory


def background_requested() -> bool:
    return os.environ.get(ENV) == "1"


def prepare_background() -> None:
    """Call before the QApplication is made."""
    if background_requested() and sys.platform == "darwin":
        os.environ.setdefault("QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM", "1")


def keep_in_background(app) -> bool:
    """Call right after the QApplication is made. Returns whether it applied."""
    if not background_requested():
        return False
    from PySide6.QtCore import QEvent, QObject, Qt

    class _NoActivate(QObject):
        def eventFilter(self, obj, event):  # noqa: N802 (Qt's name)
            if event.type() == QEvent.Polish and getattr(obj, "isWindow", None) and obj.isWindow():
                obj.setAttribute(Qt.WA_ShowWithoutActivating, True)
            return False

    app._cloudet_no_activate = _NoActivate(app)  # kept alive with the application
    app.installEventFilter(app._cloudet_no_activate)
    if sys.platform == "darwin":
        _set_activation_policy(_ACCESSORY)
    return True


def _set_activation_policy(policy: int) -> None:
    import ctypes
    import ctypes.util

    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(send)
    put = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(send)
    ns_app = get(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    if ns_app:
        put(ns_app, objc.sel_registerName(b"setActivationPolicy:"), policy)
