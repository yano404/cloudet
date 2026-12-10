"""The window's view of :class:`~cloudet.project.model.ProjectModel`.

``self.model`` is the only edit state. What older code reads as attributes
(``groups``, ``active_group_id``, ``_tree_focus``, ``_active_plane_index`` …)
are read-only properties over it: assigning them raises, and group views are
frozen, so a change that bypasses a model command fails at once instead of
silently diverging. The window redraws in :meth:`_on_model_changed`, once per
command, after the change is committed.

GUI-only data derived from a fitted entity (u–v maps, histograms, the u–v
selection rectangle) lives in :class:`EntityAux`, keyed by the entity's
content, never inside the model.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from cloudet.mark.group_model import PHASES, FrozenDict, ProjectModel, entity_indices, thaw
from cloudet.gui.common.widgets import group_color
from cloudet.ui.window_state import WindowState

# Keys of the GUI caches that used to be stored in fit entries.
AUX_KEYS = frozenset(
    {"uv", "uv_basis", "uv_local_idx", "uv_samples", "uv_rect", "residual_hist", "selection_refit"}
)
_NOT_GEOMETRY = AUX_KEYS | {"name", "name_auto"}


def _sig_default(v):
    if isinstance(v, np.ndarray):
        flat = v.reshape(-1)
        return ["nd", list(v.shape), flat[:1].tolist(), flat[-1:].tolist()]
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def entity_signature(entry: Mapping) -> str:
    """Content of a fitted entity that its derived data depends on (not its name)."""
    core = {k: v for k, v in entry.items() if k not in _NOT_GEOMETRY}
    return json.dumps(core, sort_keys=True, default=_sig_default)


class EntityAux:
    """Bounded store of GUI data derived from fitted entities.

    A slot is keyed by ``(scope, entity content)``: renaming keeps it, a refit
    (new geometry) starts empty. Identical entities share a slot, which is
    right because the data is a function of that content.
    """

    def __init__(self, max_entries: int = 64):
        self.max_entries = int(max_entries)
        self._slots: OrderedDict[tuple, dict] = OrderedDict()

    def slot(self, scope, entry: Mapping) -> dict:
        key = (scope, entity_signature(entry))
        s = self._slots.get(key)
        if s is None:
            s = self._slots[key] = {}
            while len(self._slots) > self.max_entries:
                self._slots.popitem(last=False)
        else:
            self._slots.move_to_end(key)
        return s

    def peek(self, scope, entry: Mapping) -> Mapping:
        """The slot of ``entry`` without creating it or touching the LRU order (read only; empty if none)."""
        return self._slots.get((scope, entity_signature(entry))) or {}

    def clear(self) -> None:
        self._slots.clear()


class EditStateMixin(WindowState):

    @staticmethod
    def face_entity_key(plane):
        """The geometry key of a fitted plane, independent of its name."""
        return entity_signature(plane)

    def _init_edit_state(self, repository, *, phase: str | None = None) -> None:
        """Start a fresh model (new project). Old edits are gone."""
        unsub = self._model_unsub
        if unsub is not None:
            unsub()
        kw = {} if phase is None else {"phase": phase}
        self.model = ProjectModel(repository, **kw)
        self._model_unsub = self.model.subscribe(self._on_model_changed)
        self._group_views = (None, ())
        self._entity_aux = EntityAux()
        self._unreadable_reported = set()

    # ------------------------------------------------------------------
    # read-only views
    # ------------------------------------------------------------------

    @property
    def groups(self) -> tuple[FrozenDict, ...]:
        """Frozen dict views of the open scan's groups (with ``visible`` / ``color``)."""
        model = self.model
        doc = None if model is None else model.doc()
        cached_doc, views = self._group_views
        if doc is None:
            return ()
        if cached_doc is doc:
            return views
        hidden = doc.view.hidden
        views = tuple(
            FrozenDict(
                {
                    **g.extras,
                    "id": g.id,
                    "name": g.name,
                    "indices": g.indices,
                    "clicked": g.clicked,
                    "coarse_plane": g.coarse_plane,
                    "fit": g.fit,
                    "visible": g.id not in hidden,
                    "color": group_color(g.id),
                }
            )
            for g in doc.groups
        )
        self._group_views = (doc, views)
        return views

    @property
    def active_group_id(self) -> int | None:
        return None if self.model is None else self.model.view().active_group_id

    @property
    def _tree_focus(self) -> str:
        return "group" if self.model is None else self.model.view().focus

    @property
    def _active_plane_index(self) -> int:
        return 0 if self.model is None else self.model.view().plane_index

    @property
    def _active_circle_index(self) -> int:
        return 0 if self.model is None else self.model.view().circle_index

    def _unsaved_scans(self) -> list[str]:
        """Scans (any phase) whose groups differ from disk."""
        model = self.model
        if model is None:
            return []
        dirty = sorted({sid for ph in PHASES for sid in model.dirty_sids(phase=ph)})
        return dirty

    def unsaved_scan_ids(self) -> list[str]:
        """The scans with unsaved group edits."""
        return self._unsaved_scans()

    def get_group(self, gid):
        for g in self.groups:
            if g["id"] == gid:
                return g
        return None

    def active_group(self):
        gid = self.active_group_id
        return None if gid is None else self.get_group(gid)

    # ------------------------------------------------------------------
    # fit edits (each is one model command)
    # ------------------------------------------------------------------

    def _group_fit(self, gid: int) -> dict:
        """Shallow mutable copy of a group's fit (entity lists are new lists)."""
        fit = dict(self.model.group(gid).fit or {})
        for k, v in list(fit.items()):
            if isinstance(v, list):
                fit[k] = list(v)
        return fit

    def edit_entity(self, gid: int, kind: str, index: int, **changes) -> None:
        """Change the fields of a fitted entity through the edit model."""
        self._set_entity(gid, kind, index, **changes)

    def append_entity(self, gid: int, kind: str, entry: dict) -> int:
        """Append a fitted entity and return its assigned index."""
        return self._append_entity(gid, kind, entry)

    def remove_entities(self, gid: int, kind: str, indices: Sequence[int]) -> list[Mapping]:
        """Remove fitted entities and return the records that were removed."""
        return self._remove_entities(gid, kind, indices)

    def _set_entity(self, gid: int, kind: str, index: int, **changes) -> None:
        """Replace fields of one entity; ``None`` removes a field."""
        fit = self._group_fit(gid)
        key = f"{kind}_index"
        ents = fit.get(f"{kind}s") or []
        for k, e in enumerate(ents):
            if int(e.get(key, k)) == int(index):
                new = dict(e)
                for name, value in changes.items():
                    if value is None:
                        new.pop(name, None)
                    else:
                        new[name] = value
                ents[k] = new
                break
        else:
            raise KeyError(f"group {gid} has no {kind} {index}")
        self.model.update_group(gid, fit=fit)

    def _append_entity(self, gid: int, kind: str, entry: dict) -> int:
        """Add an entity with the next free ``<kind>_index``; returns that index."""
        fit = self._group_fit(gid)
        fit.setdefault("planes", [])
        ents = list(fit.get(f"{kind}s") or [])
        used = entity_indices(fit, kind)
        index = max(used) + 1 if used else 0
        ents.append({**entry, f"{kind}_index": index})
        fit[f"{kind}s"] = ents
        self.model.update_group(gid, fit=fit)
        return index

    def _remove_entities(self, gid: int, kind: str, indices: Sequence[int]) -> list[Mapping]:
        """Drop entities of ``kind``; removing planes also drops circles on them.

        Removing the last plane clears the fit. Returns the removed entities.
        """
        drop = {int(i) for i in indices}
        fit = self._group_fit(gid)
        key = f"{kind}_index"
        ents = fit.get(f"{kind}s") or []
        gone = [e for k, e in enumerate(ents) if int(e.get(key, k)) in drop]
        if not gone:
            return []
        keep = [e for k, e in enumerate(ents) if int(e.get(key, k)) not in drop]
        fit[f"{kind}s"] = keep
        if kind == "plane":
            if not keep:
                fit = None
            elif fit.get("circles"):
                fit["circles"] = [
                    c for c in fit["circles"] if int(c.get("support_plane_index", 0)) not in drop
                ]
        self.model.update_group(gid, fit=fit)
        return gone

    # ------------------------------------------------------------------
    # GUI-only derived data
    # ------------------------------------------------------------------

    def aux(self, entry: Mapping) -> dict:
        """Mutable GUI slot (u–v cache, rectangle …) for a fitted entity."""
        if self._entity_aux is None:
            self._entity_aux = EntityAux()
        model = self.model
        scope = None if model is None else (model.phase, model.open_sid)
        return self._entity_aux.slot(scope, entry)

    def aux_peek(self, entry: Mapping) -> Mapping:
        """:meth:`aux` for reading only: no slot is made, no other slot is pushed out."""
        if self._entity_aux is None:
            return {}
        model = self.model
        scope = None if model is None else (model.phase, model.open_sid)
        return self._entity_aux.peek(scope, entry)

    # ------------------------------------------------------------------
    # redraw
    # ------------------------------------------------------------------

    def _on_model_changed(self, change) -> None:
        """Redraw everything that shows edit state. Never issues commands.

        A drawing error propagates to the command's caller (the edit itself is
        already committed and stays).
        """
        self._render_edit_state(change)

    def _render_edit_state(self, change) -> None:
        with self._rendering_held():  # one render of the 3D view per change
            self._render_edit_state_now(change)

    def _render_edit_state_now(self, change) -> None:
        self.groups_panel.refresh_tree()
        self.uv_panel.show_uv_for_selection()
        self.view_inputs_changed()  # the 3D view follows the edit state (and the u-v just shown)
        self.reduction_panel.fill_bind_combo()
        self.sync_action_states()
        self.signals.notify(self.signals.edit_state_changed, change)
        self._report_unreadable_groups()

    def _report_unreadable_groups(self) -> None:
        """Tell the user once about groups on disk that could not be read.

        They stay on disk untouched (saving never deletes them). The dialog
        opens after the current command, outside the change notification.
        """
        doc = self.model.doc()
        if doc is None or not doc.unreadable:
            return
        key = (self.model.phase, self.model.open_sid, tuple(sorted(doc.unreadable)))
        if key in self._unreadable_reported:
            return
        self._unreadable_reported.add(key)
        lines = "\n".join(f"  G{gid}: {why}" for gid, why in sorted(doc.unreadable.items()))
        msg = (
            f"{len(doc.unreadable)} group(s) of scan {self.model.open_sid} could not be read "
            f"and are not shown. Their files are kept as they are; saving does not "
            f"delete or reuse them.\n\n{lines}"
        )
        self.status(f"{len(doc.unreadable)} unreadable group(s) kept on disk")
        QTimer.singleShot(0, lambda: QMessageBox.warning(self, "Unreadable groups", msg))


__all__ = ["AUX_KEYS", "EditStateMixin", "EntityAux", "entity_signature", "thaw"]
