"""Structure of the main window: a small core plus independent panels.

The window (``CloudetAppWindow`` = ``WindowState`` + ``EditStateMixin`` +
``AppCommonMixin``) holds what every part shares. Each dock / feature is a
panel object (``*Panel``) that reaches the window only through ``self.win``
and other panels only through ``self.win.<name>_panel``. These checks keep it
that way, statically:

- a panel uses only its own attributes on ``self``; everything else goes
  through ``self.win`` (no hidden shared namespace);
- every ``win.<name>`` / ``win.<panel>.<name>`` resolves on its class, so a
  rename or typo fails here instead of on a rarely used path;
- window attributes that panels write are declared on ``WindowState``, and
  each attribute has one writer module;
- no ``hasattr`` / ``getattr(self, "x")`` probing;
- the open cloud is replaced only by ``WindowState._set_cloud`` /
  ``_attach_to_cloud``; docks the workspace finds by name live on the window.
"""

from __future__ import annotations

import ast
import collections
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from cloudet.ui.window_state import WindowState  # noqa: E402

UI = Path(__file__).resolve().parents[1] / "cloudet" / "ui"
CORE_CLASSES = {"WindowState", "EditStateMixin", "AppCommonMixin", "CloudetAppWindow"}


def _modules():
    for path in sorted(UI.glob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _classes(kind):
    """(module, ClassDef) for panels (``kind="panel"``) or the window core (``"core"``)."""
    for path, tree in _modules():
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if kind == "panel" and node.name.endswith("Panel"):
                yield path.name, node
            if kind == "core" and node.name in CORE_CLASSES:
                yield path.name, node


def _owned(cls: ast.ClassDef) -> set[str]:
    """Names a class defines: methods, class attributes, attributes it assigns on self."""
    names = set()
    for stmt in cls.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            names |= {t.id for t in stmt.targets if isinstance(t, ast.Name)}
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    for node in ast.walk(cls):
        if _is_self_attr(node) and isinstance(node.ctx, ast.Store):
            names.add(node.attr)
        if (  # widgets made by setattr(self, name, ...) with a computed name
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "self"
        ):
            names.add("<dynamic>")
    return names


def _is_self_attr(node) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"


def _win_chain(node):
    """For ``self.win.a`` → ('a',); for ``self.win.p_panel.b`` → ('p_panel', 'b')."""
    if not isinstance(node, ast.Attribute):
        return None
    inner = node.value
    if _is_self_attr(inner) and inner.attr == "win":
        return (node.attr,)
    if isinstance(inner, ast.Attribute) and _is_self_attr(inner.value) and inner.value.attr == "win":
        return (inner.attr, node.attr)
    return None


PANELS = {cls.name: (module, cls) for module, cls in _classes("panel")}
PANEL_ATTR = {}  # "groups_panel" -> panel class name, from the window's __init__
for _module, _cls in _classes("core"):
    for _node in ast.walk(_cls):
        if (
            isinstance(_node, ast.Assign)
            and len(_node.targets) == 1
            and _is_self_attr(_node.targets[0])
            and _node.targets[0].attr.endswith("_panel")
            and isinstance(_node.value, ast.Call)
            and isinstance(_node.value.func, ast.Name)
        ):
            PANEL_ATTR[_node.targets[0].attr] = _node.value.func.id


def _window_class():
    from cloudet.ui.main_window import CloudetAppWindow

    return CloudetAppWindow


def test_window_is_composed_of_all_panels():
    assert set(PANEL_ATTR.values()) == set(PANELS), (PANEL_ATTR, sorted(PANELS))


def test_panels_are_independent_objects():
    for name, (module, cls) in PANELS.items():
        bases = [ast.unparse(b) for b in cls.bases]
        assert not bases, f"{module}: {name} must not inherit window classes ({bases})"


def test_panels_use_only_their_own_attributes_on_self():
    bad = []
    for name, (module, cls) in PANELS.items():
        own = _owned(cls)
        for node in ast.walk(cls):
            if _is_self_attr(node) and node.attr != "win" and node.attr not in own:
                if "<dynamic>" in own and node.attr.startswith("rd_"):
                    continue
                bad.append(f"{module}:{node.lineno} self.{node.attr}")
    assert not bad, "reach shared state through self.win:\n" + "\n".join(sorted(set(bad)))


def test_cross_object_references_resolve():
    window = _window_class()
    owned = {pname: _owned(cls) for pname, (_m, cls) in PANELS.items()}
    bad = []

    def check_panel(attr_name, name, where):
        pclass = PANEL_ATTR.get(attr_name)
        if pclass is None:
            bad.append(f"{where}: unknown panel {attr_name}")
        elif name not in owned[pclass]:
            bad.append(f"{where}: {pclass} has no {name}")

    for pname, (module, cls) in PANELS.items():
        for node in ast.walk(cls):
            chain = _win_chain(node)
            if chain is None:
                continue
            where = f"{module}:{node.lineno}"
            if len(chain) == 2 and chain[0].endswith("_panel"):
                check_panel(chain[0], chain[1], where)
            elif len(chain) == 1 and not chain[0].endswith("_panel") and not hasattr(window, chain[0]):
                bad.append(f"{where}: window has no {chain[0]}")
    for module, cls in _classes("core"):
        for node in ast.walk(cls):
            if isinstance(node, ast.Attribute) and _is_self_attr(node.value) and node.value.attr.endswith("_panel"):
                check_panel(node.value.attr, node.attr, f"{module}:{node.lineno}")
    assert not bad, "\n".join(sorted(set(bad)))


def test_window_attributes_written_by_panels_are_declared():
    bad = []
    for name, (module, cls) in PANELS.items():
        for node in ast.walk(cls):
            chain = _win_chain(node)
            if chain and len(chain) == 1 and isinstance(node.ctx, ast.Store) and not hasattr(WindowState, chain[0]):
                bad.append(f"{module}:{node.lineno} win.{chain[0]}")
    assert not bad, "declare shared window state on WindowState:\n" + "\n".join(bad)


def test_each_window_attribute_has_one_writer_module():
    writers = collections.defaultdict(set)
    for module, cls in _classes("core"):
        if module == "main_window.py":  # composition root: initial values only
            continue
        for node in ast.walk(cls):
            if _is_self_attr(node) and isinstance(node.ctx, ast.Store):
                writers[node.attr].add(module)
    for name, (module, cls) in PANELS.items():
        for node in ast.walk(cls):
            chain = _win_chain(node)
            if chain and len(chain) == 1 and isinstance(node.ctx, ast.Store):
                writers[chain[0]].add(module)
    shared = {a: sorted(m) for a, m in writers.items() if len(m) > 1}
    assert not shared, "assign through the owner's method instead:\n" + "\n".join(
        f"{a}: {m}" for a, m in sorted(shared.items())
    )


def test_no_attribute_probing_on_self():
    bad = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("hasattr", "getattr")
                and len(node.args) >= 2
                and isinstance(node.args[0], (ast.Name, ast.Attribute))
                and ast.unparse(node.args[0]) in ("self", "self.win")
                and isinstance(node.args[1], ast.Constant)
            ):
                bad.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
    assert not bad, "declare the attribute and read it directly:\n" + "\n".join(bad)


def test_open_cloud_has_one_owner():
    owned = {"_cloud", "full_points", "grid", "_base_display_xyz", "cloud_path"}
    bad = []
    for path, tree in _modules():
        if path.name == "window_state.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and node.attr in owned:
                bad.append(f"{path.name}:{node.lineno} .{node.attr} =")
    assert not bad, "use _set_cloud / _attach_to_cloud:\n" + "\n".join(bad)


def test_docks_named_by_the_workspace_live_on_the_window():
    """The workspace finds docks by name on the window (getattr(win, name))."""
    from cloudet.ui.workspace import WORKSPACE_INFO
    from cloudet.ui.workspace_panel import _WS_RIGHT_DOCKS

    names = set(_WS_RIGHT_DOCKS) | {d for info in WORKSPACE_INFO.values() for d in info.docks}
    missing = sorted(n for n in names if not hasattr(WindowState, n))
    assert not missing, f"declare these docks on WindowState: {missing}"


def test_event_loop_is_pumped_only_through_the_input_gate():
    """Long steps repaint with win._pump(), which drops user input meanwhile.

    A bare processEvents() lets a click run another action in the middle of
    this one (and, inside a model command, a nested command).
    """
    bad = []
    for path, tree in _modules():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if path.name == "app_common.py" and fn.name == "_pump":
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Attribute) and node.attr == "processEvents":
                    bad.append(f"{path.name}:{node.lineno} in {fn.name}")
    assert not bad, "use self.win._pump():\n" + "\n".join(bad)


def test_worker_threads_are_children_of_the_window():
    """closeEvent waits for the window's child QThreads; a worker made without
    the window as parent would be destroyed while running and abort the app."""
    workers = set()
    for path, tree in _modules():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and any(ast.unparse(b) in ("QThread", "Worker") for b in node.bases):
                workers.add(node.name)
    assert workers, "no QThread subclasses found"
    bad = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in workers:
                args = [ast.unparse(a) for a in node.args] + [ast.unparse(k.value) for k in node.keywords]
                window = path.name in ("app_common.py", "edit_state.py", "main_window.py")  # self is the window
                if "self.win" not in args and not (window and "self" in args):  # a panel's self is not a QObject
                    bad.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
    assert not bad, "create workers with the window as parent:\n" + "\n".join(bad)



def test_every_worker_thread_is_a_worker_that_can_stop():
    """closeEvent stops and waits for findChildren(Worker); a bare QThread would be missed."""
    from PySide6.QtCore import QThread

    import cloudet.ui as ui_pkg
    from cloudet.ui.workers import Worker

    import importlib
    import pkgutil

    bad = []
    for info in pkgutil.iter_modules(ui_pkg.__path__):
        mod = importlib.import_module(f"cloudet.ui.{info.name}")
        for obj in vars(mod).values():
            if isinstance(obj, type) and issubclass(obj, QThread) and obj.__module__ == mod.__name__:
                if not issubclass(obj, Worker) or obj is not Worker and obj.stop is Worker.stop:
                    bad.append(f"{mod.__name__}.{obj.__name__}")
    assert not bad, "derive workers from cloudet.ui.workers.Worker and define stop():\n" + "\n".join(bad)



def _panels_with_background() -> list[str]:
    """Window attributes (``self.<x>_panel = Cls(self)`` in __init__) whose class has _finish_background."""
    import cloudet.ui.main_window as mw

    init = next(n for n in ast.walk(ast.parse(Path(mw.__file__).read_text(encoding="utf-8")))
                if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    out = []
    for node in ast.walk(init):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute) and node.targets[0].attr.endswith("_panel")):
            cls = getattr(mw, node.value.func.id)
            if hasattr(cls, "_finish_background"):
                out.append(node.targets[0].attr)
    assert out, "no panel with _finish_background found"
    return out


def _close_window(confirm: bool, n_workers: int = 3):
    """Run CloudetAppWindow.closeEvent on a bare window with recording workers.

    Returns (calls, accepted, workers): every stop / _finish_background / wait
    in call order, and whether the close went ahead.
    """
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace

    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QApplication, QMainWindow

    from cloudet.ui.main_window import CloudetAppWindow
    from cloudet.ui.workers import Worker

    QApplication.instance() or QApplication([])
    calls = []

    class Bare(CloudetAppWindow):
        def __init__(self):  # only the Qt window; closeEvent needs nothing else
            QMainWindow.__init__(self)

    class Recorder(Worker):
        def stop(self):
            calls.append(("stop", self.objectName()))

        def wait(self, *args):
            calls.append(("wait", self.objectName()))
            return True

    win = Bare()
    win.scans_panel = SimpleNamespace(confirm_close=lambda: confirm)
    win.workspace_panel = SimpleNamespace(save_current_layout=lambda: calls.append(("layout", "")))
    for attr in _panels_with_background():
        setattr(win, attr, SimpleNamespace(_finish_background=lambda attr=attr: calls.append(("finish", attr))))
    workers = []
    for k in range(n_workers):
        w = Recorder(win)
        w.setObjectName(f"w{k}")
        workers.append(w)
    event = QCloseEvent()
    if confirm:
        event.ignore()  # so "accepted" is closeEvent's doing (a new event starts accepted)
    win.closeEvent(event)
    return calls, event.isAccepted(), [w.objectName() for w in workers]


def test_close_stops_every_worker_then_finishes_panels_then_waits_for_each():
    """Closing keeps the dock layout, asks every worker to stop before waiting for any (the waits
    overlap), drops the panels' pending results in between, and waits for every worker (a
    QThread destroyed while running aborts the process)."""
    calls, accepted, names = _close_window(confirm=True)
    assert accepted
    kinds = [kind for kind, _ in calls]
    n = len(names)
    m = len(_panels_with_background())
    assert kinds == ["layout"] + ["stop"] * n + ["finish"] * m + ["wait"] * n, calls
    assert sorted(w for k, w in calls if k == "stop") == sorted(names)
    assert sorted(w for k, w in calls if k == "wait") == sorted(names)
    assert sorted(w for k, w in calls if k == "finish") == sorted(_panels_with_background())


def test_cancelled_close_touches_no_worker():
    """When the user cancels (unsaved changes), nothing is stopped or waited for, nor saved."""
    calls, accepted, _ = _close_window(confirm=False)
    assert not accepted
    assert calls == []


def test_the_3d_view_is_drawn_by_its_listeners_only():
    """Owners of the view's inputs say they changed (win._view_inputs_changed); only the window's
    listeners draw (design notes): no panel calls the render panel's drawing, and
    the overlays are drawn by their owner only."""
    import re

    ui = Path(__file__).resolve().parents[1] / "cloudet" / "ui"
    drawing = re.compile(r"\b(sync_view|_sync_base|_sync_group_actors|_sync_active_box|_draw_active_box)\(")
    gone = re.compile(r"\b(refresh_base_actor|refresh_group_actors|refresh_active_plane_bbox|"
                      r"_set_actor_point_sizes_only|_remove_group_actors)\b")
    bad = []
    for f in sorted(ui.glob("*.py")):
        src = f.read_text(encoding="utf-8")
        if f.name not in ("render_panel.py", "main_window.py") and drawing.search(src):
            bad.append(f"{f.name}: calls the render panel's drawing")
        if f.name != "scans_panel.py" and "_ms_draw_overlays(" in src:
            bad.append(f"{f.name}: draws the overlays")
        if gone.search(src):
            bad.append(f"{f.name}: {gone.search(src).group(1)}")
    assert bad == []


def _view_state(log):
    from cloudet.ui.window_state import WindowState

    w = WindowState()
    w._view_prepare = lambda: log.append("prepare")
    w._view_sync = lambda: log.append("sync")
    return w


def test_view_notifications_inside_a_batch_sync_once_at_its_end_then_what_waited():
    log = []
    w = _view_state(log)
    with w._view_batch():
        w._view_inputs_changed()
        w._after_view_sync(lambda: log.append("camera"))
        w._view_inputs_changed()
        assert log == []
    assert log == ["prepare", "sync", "camera"]
    log.clear()
    with w._view_batch():
        w._after_view_sync(lambda: log.append("labels"))  # nothing changed: what waited still runs
    assert log == ["labels"]


def test_a_notification_during_a_sync_syncs_again_and_none_nests():
    log = []
    w = _view_state(log)
    n = {"sync": 0}

    def sync():
        n["sync"] += 1
        log.append(f"sync{n['sync']}-start")
        if n["sync"] == 1:
            w._view_inputs_changed()  # e.g. display points attached while preparing
            with w._view_batch():
                w._after_view_sync(lambda: log.append("after"))
        log.append(f"sync{n['sync']}-end")

    w._view_sync = sync
    w._view_inputs_changed()
    assert log == ["prepare", "sync1-start", "sync1-end", "prepare", "sync2-start", "sync2-end", "after"]


def test_a_failed_sync_drops_what_waited_for_it_and_a_batch_raises_its_own_error():
    log = []
    w = _view_state(log)

    def broken():
        raise RuntimeError("drawing failed")

    w._view_sync = broken
    with pytest.raises(RuntimeError, match="drawing failed"):
        with w._view_batch():
            w._view_inputs_changed()
            w._after_view_sync(lambda: log.append("camera"))
    assert not w._view_running and w._view_after == () and "camera" not in log
    with pytest.raises(KeyError, match="the batch's own"):  # not the sync's failure
        with w._view_batch():
            w._view_inputs_changed()
            raise KeyError("the batch's own")
    w._view_sync = lambda: log.append("sync")
    w._view_inputs_changed()  # still works
    assert log[-1] == "sync"
