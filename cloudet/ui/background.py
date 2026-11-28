"""Run a real Qt window without taking the user's focus (tests and screenshots on macOS).

With ``CLOUDET_BACKGROUND=1`` a cloudet process never comes to the front: the windows open, VTK
renders into them and they can be grabbed, while the user keeps typing in another application.

- Before the QApplication: ``QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM=1``, so Qt does not
  turn the (unbundled) Python process into a foreground application.
- After it: the application's activation policy is set to *accessory* (no Dock icon, never activated
  on its own), every top-level window is shown without activating (``WA_ShowWithoutActivating``),
  and NSApplication's own ways to activate the process (``activateIgnoringOtherApps:``, ``activate``)
  do nothing: a modal dialog (``exec()``) asks Cocoa to activate, which succeeds when the terminal
  that launched the process is the active application. Each blocked call is counted
  (:func:`blocked_activations`); with ``CLOUDET_BACKGROUND_LOG=1`` it is also said on stderr.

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
        _block_activation()
    return True


_blocked: dict[str, int] = {}
_keep: list = []  # the replacement methods, alive as long as the process


def blocked_activations() -> dict[str, int]:
    """How many times each NSApplication activation was blocked in this process."""
    return dict(_blocked)


def _block_activation() -> None:
    """Replace NSApplication's activation methods by ones that only count the call."""
    import ctypes
    import ctypes.util

    if _keep:
        return
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.class_replaceMethod.restype = ctypes.c_void_p
    objc.class_replaceMethod.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    cls = objc.objc_getClass(b"NSApplication")
    if not cls:
        return

    def counter(name):
        def blocked(_self, _sel, *_args):
            _blocked[name] = _blocked.get(name, 0) + 1
            if os.environ.get("CLOUDET_BACKGROUND_LOG") == "1":
                print(f"cloudet background: blocked NSApplication {name}", file=sys.stderr, flush=True)
        return blocked

    for name, types, proto in (
        ("activateIgnoringOtherApps:", b"v@:c", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)),
        ("activate", b"v@:", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)),
    ):
        imp = proto(counter(name))
        _keep.append(imp)
        objc.class_replaceMethod(cls, objc.sel_registerName(name.encode()), ctypes.cast(imp, ctypes.c_void_p), types)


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
