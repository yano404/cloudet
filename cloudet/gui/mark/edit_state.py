"""Read Mark edits from the project model and cache derived entity data."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import numpy as np

from cloudet.gui.common.widgets import plane_color
from cloudet.gui.project_selection import CircleKey
from cloudet.mark.plane_model import FrozenDict, ProjectModel, entity_indices, thaw

# Derived display fields do not identify an entity's geometry.
AUX_KEYS = frozenset(
    {"uv", "uv_basis", "uv_local_idx", "uv_samples", "uv_rect", "residual_hist", "selection_refit"}
)
_NOT_GEOMETRY = AUX_KEYS | {"name", "name_auto"}

# Retain the most recently used entity display data across selections.
_ENTITY_DISPLAY_CAPACITY = 64


def _signature_value(value):
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        return ["nd", list(value.shape), flat[:1].tolist(), flat[-1:].tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def entity_signature(entry: Mapping) -> str:
    """Content of a fitted entity that its derived data depends on (not its name)."""
    geometry = {name: value for name, value in entry.items() if name not in _NOT_GEOMETRY}
    return json.dumps(geometry, sort_keys=True, default=_signature_value)


class EntityAux:
    """Bounded store of GUI data derived from fitted entities.

    A slot is keyed by ``(scope, entity content)``: renaming keeps it, a refit
    (new geometry) starts empty. Identical entities share a slot, which is
    right because the data is a function of that content.
    """

    def __init__(self, max_entries: int = _ENTITY_DISPLAY_CAPACITY):
        self.max_entries = int(max_entries)
        self._slots: OrderedDict[tuple, dict] = OrderedDict()

    def slot(self, scope, entry: Mapping) -> dict:
        """Return editable display data, keeping the entity in the cache."""
        key = (scope, entity_signature(entry))
        slot = self._slots.get(key)
        if slot is None:
            slot = self._slots[key] = {}
            while len(self._slots) > self.max_entries:
                self._slots.popitem(last=False)
        else:
            self._slots.move_to_end(key)
        return slot

    def peek(self, scope, entry: Mapping) -> Mapping:
        """The slot of ``entry`` without creating it or touching the LRU order (read only; empty if none)."""
        return self._slots.get((scope, entity_signature(entry))) or {}

    def clear(self) -> None:
        """Discard the cached display data."""
        self._slots.clear()


class MarkEdits:
    """Use the shared edit model and own the display data derived from it."""

    def __init__(self, project, *, changed, unreadable, saved=None):
        self.project = project
        self._changed = changed
        self._saved = saved
        self._unreadable = unreadable
        self._unsubscribe_model = None
        self._plane_views = (None, ())
        self._entity_aux = EntityAux()
        self._unreadable_reported = set()

    def open(self, repository) -> None:
        """Start a fresh model (new project). Old edits are gone."""
        self.close()
        model = ProjectModel(repository)
        self.project.bind_mark(model, saved=self._saved)
        self._unsubscribe_model = model.subscribe(self._on_model_changed)
        self._plane_views = (None, ())
        self._entity_aux = EntityAux()
        self._unreadable_reported = set()

    def close(self) -> None:
        """Stop forwarding notifications from the open scan's editing model."""
        unsubscribe, self._unsubscribe_model = self._unsubscribe_model, None
        if unsubscribe is not None:
            unsubscribe()

    # ------------------------------------------------------------------
    # read-only views
    # ------------------------------------------------------------------

    @property
    def planes(self) -> tuple[FrozenDict, ...]:
        """Frozen dict views of the open scan's planes (with ``visible`` / ``color``)."""
        model = self.project.mark
        document = None if model is None else model.doc()
        cached_document, views = self._plane_views
        if document is None:
            return ()
        if cached_document is document:
            return views
        hidden = document.view.hidden
        views = tuple(
            FrozenDict(
                {
                    **plane.extras,
                    "id": plane.id,
                    "name": plane.name,
                    "indices": plane.indices,
                    "clicked": plane.clicked,
                    "coarse_plane": plane.coarse_plane,
                    "fit": plane.fit,
                    "visible": plane.id not in hidden,
                    "color": plane_color(plane.id),
                }
            )
            for plane in document.planes
        )
        self._plane_views = (document, views)
        return views

    @property
    def active_plane_id(self) -> int | None:
        """Return the active plane's identifier for the open scan."""
        return None if self.project.mark is None else self.project.mark.view().active_plane_id

    @property
    def focus_kind(self) -> str:
        """Identify whether focus is on plane or marker editing."""
        return "plane" if self.project.mark is None else self.project.mark.view().focus

    @property
    def circle_index(self) -> int:
        """Return the edit view's current circle index."""
        return 0 if self.project.mark is None else self.project.mark.view().circle_index

    @property
    def selected_marker(self):
        """Return the selected circle's scan, plane and index together."""
        model = self.project.mark
        key = self.project.selection.first(CircleKey)
        return key.record_key if model is not None and key is not None and key.scan == model.open_sid else None

    @property
    def selected_circle(self) -> int | None:
        """The focused circle's index on its active plane."""
        marker = self.selected_marker
        return None if marker is None else marker[2]

    def select_marker(self, marker):
        """Select a marker on the currently open scan."""
        self.project.select_mark_circle(CircleKey(*marker))

    def get_plane(self, gid):
        """Find the display record of a plane on the open scan."""
        for plane in self.planes:
            if plane["id"] == gid:
                return plane
        return None

    def active_plane(self):
        """Return the active plane's display record, when available."""
        plane_id = self.active_plane_id
        return None if plane_id is None else self.get_plane(plane_id)

    # ------------------------------------------------------------------
    # fit edits (each is one model command)
    # ------------------------------------------------------------------

    def _mutable_fit(self, plane_id: int, scan_id=None) -> dict:
        """Shallow mutable copy of a plane's fit (entity lists are new lists)."""
        fit = dict(self.project.mark.plane(plane_id, scan_id).fit or {})
        for name, value in list(fit.items()):
            if isinstance(value, list):
                fit[name] = list(value)
        return fit

    def edit_entity(self, gid: int, kind: str, index: int, *, sid=None, **changes) -> None:
        """Replace fields of one entity; ``None`` removes a field."""
        fit = self._mutable_fit(gid, sid)
        key = f"{kind}_index"
        entities = fit.get(f"{kind}s") or []
        for offset, entity in enumerate(entities):
            if int(entity.get(key, offset)) == int(index):
                updated = dict(entity)
                for name, value in changes.items():
                    if value is None:
                        updated.pop(name, None)
                    else:
                        updated[name] = value
                entities[offset] = updated
                break
        else:
            raise KeyError(f"plane {gid} has no {kind} {index}")
        self.project.mark.update_plane(gid, fit=fit, sid=sid)

    def append_entity(self, gid: int, kind: str, entry: dict) -> int:
        """Add an entity with the next free ``<kind>_index``; returns that index."""
        fit = self._mutable_fit(gid)
        fit.setdefault("plane", None)
        entities = list(fit.get(f"{kind}s") or [])
        used = entity_indices(fit, kind)
        index = max(used) + 1 if used else 0
        entities.append({**entry, f"{kind}_index": index})
        fit[f"{kind}s"] = entities
        self.project.mark.update_plane(gid, fit=fit)
        return index

    def remove_entities(self, gid: int, kind: str, indices: Sequence[int]) -> list[Mapping]:
        """Drop selected markers and return the removed entries."""
        removed_indices = {int(i) for i in indices}
        fit = self._mutable_fit(gid)
        key = f"{kind}_index"
        entities = fit.get(f"{kind}s") or []
        removed = [entity for offset, entity in enumerate(entities) if int(entity.get(key, offset)) in removed_indices]
        if not removed:
            return []
        fit[f"{kind}s"] = [
            entity for offset, entity in enumerate(entities) if int(entity.get(key, offset)) not in removed_indices
        ]
        self.project.mark.update_plane(gid, fit=fit)
        return removed

    # ------------------------------------------------------------------
    # GUI-only derived data
    # ------------------------------------------------------------------

    def aux(self, entry: Mapping) -> dict:
        """Mutable GUI slot (u–v cache, rectangle …) for a fitted entity."""
        if self._entity_aux is None:
            self._entity_aux = EntityAux()
        model = self.project.mark
        scope = None if model is None else model.open_sid
        return self._entity_aux.slot(scope, entry)

    def aux_peek(self, entry: Mapping) -> Mapping:
        """:meth:`aux` for reading only: no slot is made, no other slot is pushed out."""
        if self._entity_aux is None:
            return {}
        model = self.project.mark
        scope = None if model is None else model.open_sid
        return self._entity_aux.peek(scope, entry)

    # ------------------------------------------------------------------
    # redraw
    # ------------------------------------------------------------------

    def _on_model_changed(self, change) -> None:
        """Redraw everything that shows edit state. Never issues commands.

        A drawing error propagates to the command's caller (the edit itself is
        already committed and stays).
        """
        self._changed(change)
        self._report_unreadable_planes()

    def _report_unreadable_planes(self) -> None:
        """Tell the user once about planes on disk that could not be read.

        They stay on disk untouched (saving never deletes them). The dialog
        opens after the current command, outside the change notification.
        """
        doc = self.project.mark.doc()
        if doc is None or not doc.unreadable:
            return
        key = (self.project.mark.open_sid, tuple(sorted(doc.unreadable)))
        if key in self._unreadable_reported:
            return
        self._unreadable_reported.add(key)
        lines = "\n".join(f"  p{gid}: {why}" for gid, why in sorted(doc.unreadable.items()))
        msg = (
            f"{len(doc.unreadable)} plane(s) of scan {self.project.mark.open_sid} could not be read "
            f"and are not shown. Their files are kept as they are; saving does not "
            f"delete or reuse them.\n\n{lines}"
        )
        self._unreadable(len(doc.unreadable), msg)


__all__ = ["AUX_KEYS", "MarkEdits", "EntityAux", "entity_signature", "thaw"]
