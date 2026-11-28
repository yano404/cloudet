"""Run a real Qt window without taking the user's focus (tests and screenshots on macOS).

With ``CLOUDET_BACKGROUND=1`` a cloudet process never comes to the front: the windows open, VTK
renders into them and they can be grabbed, while the user keeps typing in another application.

- Before the QApplication: ``QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM=1``, so Qt does not
  turn the (unbundled) Python process into a foreground application.
- After it: the application's activation policy is set to *accessory* (no Dock icon, never activated
  on its own), every top-level window is shown without activating (``WA_ShowWithoutActivating``),
  and the ways to activate the process (NSApplication's ``activateIgnoringOtherApps:`` and
  ``activate``, NSRunningApplication's ``activateWithOptions:`` and ``activateFromApplication:options:``)
  do nothing: a modal dialog (``exec()``) asks Cocoa to activate, which succeeds when the terminal
  that launched the process is the active application. Each blocked call is counted
  (:func:`blocked_activations`); with ``CLOUDET_BACKGROUND_LOG=1`` it is also said on stderr.
- Should the process become active by any other way all the same, it gives the activation back at
  once (``[NSApp deactivate]``, the previous application comes back to the front).
- ``CLOUDET_FOCUS_TRACE=<file>``: each process appends, with the time, its start (its arguments: the
  scenario), every blocked call and every activation it gave back, to find what took the focus.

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
    global _trace_path, _log  # read once: a test harness may clear CLOUDET_* afterwards
    _trace_path = os.environ.get("CLOUDET_FOCUS_TRACE") or None
    _log = os.environ.get("CLOUDET_BACKGROUND_LOG") == "1"
    _trace("start " + " ".join(sys.argv[1:]))
    if sys.platform == "darwin":
        _set_activation_policy(_ACCESSORY)
        _block_activation()

        def give_back(state):
            if state == Qt.ApplicationActive:
                _blocked["became active"] = _blocked.get("became active", 0) + 1
                _trace("became active: gave it back")
                _send_void(b"deactivate")

        app.applicationStateChanged.connect(give_back)
    return True


_trace_path: str | None = None
_log = False


def _trace(text: str) -> None:
    path = _trace_path
    if not path:
        return
    import time

    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d} pid {os.getpid()} {text}\n")
    except OSError:
        pass


def _send_void(selector: bytes) -> None:
    """``[NSApp <selector>]`` (no arguments, no result)."""
    import ctypes
    import ctypes.util

    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(send)
    void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(send)
    ns_app = get(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    if ns_app:
        void(ns_app, objc.sel_registerName(selector))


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
            _trace(f"blocked {name}")
            if _log:
                print(f"cloudet background: blocked NSApplication {name}", file=sys.stderr, flush=True)
        return blocked

    def counter_no(name):  # the BOOL-returning ones: say "not activated"
        inner = counter(name)

        def blocked(*args):
            inner(*args)
            return False
        return blocked

    void2 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)
    void3 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)
    bool3 = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
    bool4 = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
    running = objc.objc_getClass(b"NSRunningApplication")  # only this process calls it on itself
    for klass, name, types, proto, make in (
        (cls, "activateIgnoringOtherApps:", b"v@:c", void3, counter),
        (cls, "activate", b"v@:", void2, counter),
        (running, "activateWithOptions:", b"c@:Q", bool3, counter_no),
        (running, "activateFromApplication:options:", b"c@:@Q", bool4, counter_no),
    ):
        if not klass:
            continue
        imp = proto(make(name))
        _keep.append(imp)
        objc.class_replaceMethod(klass, objc.sel_registerName(name.encode()), ctypes.cast(imp, ctypes.c_void_p), types)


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
