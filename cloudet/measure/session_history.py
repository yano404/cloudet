"""Edit and replay a session's construction history."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.measure.reduction_session import ReductionSession

import copy
from cloudet.measure.frame import ALIGNED_ENTITY_IDS, is_aligned_id
from cloudet.data.schema import migrate_construct_step
from cloudet.measure.recipe_checks import (
    frame_ref_ids,
    _measure_operand_ids,
    _validate_frame_spec,
    _validate_measure_spec,
)


_REF_KEYS = ( "id", "plane", "plane_a", "plane_b", "plane_c", "line", "line_a", "line_b", "point", "point_a", "point_b", "axis", "source_plane", "destination_plane", "parents",)


def _rewrite_id_refs(obj: dict, old_id: str, new_id: str) -> None:
    """Replace ``old_id`` with ``new_id`` in construct/record id fields."""
    for key in _REF_KEYS:
        val = obj.get(key)
        if val == old_id:
            obj[key] = new_id
        elif isinstance(val, list):
            obj[key] = [new_id if x == old_id else x for x in val]


def construct_operand_ids(step: dict) -> set[str]:
    """Ids this construct step reads (not its own result id)."""
    out: set[str] = set()
    for key in _REF_KEYS:
        if key == "id":
            continue
        val = step.get(key)
        if isinstance(val, str) and val:
            out.add(val)
        elif isinstance(val, list):
            out.update(str(x) for x in val if x)
    return out


class SessionHistory:
    """Edit and replay a session's construction history."""

    def construct_step(self, entity_id: str) -> dict | None:
        """Copy of the construct step that produced ``entity_id``, if any."""
        entity_id = str(entity_id)
        for step in self._construct:
            if str(step.get("id")) == entity_id:
                return dict(step)
        return None

    def operand_ids_before(self, entity_id: str) -> set[str]:
        """Ids a construct step may read: scanned faces and earlier results."""
        entity_id = str(entity_id)
        idx = next(
            (i for i, s in enumerate(self._construct) if str(s.get("id")) == entity_id),
            None,
        )
        if idx is None:
            raise KeyError(f"{entity_id!r} is not a construct step")
        allowed = set(self._face_specs)
        for step in self._construct[:idx]:
            sid = str(step.get("id") or "")
            if sid:
                allowed.add(sid)
        return allowed

    def replace_construct_step(self, entity_id: str, step: dict) -> None:
        """Replace one construct step (same id) and replay from scanned faces.

        Operands must be scanned faces or earlier construct results — not this
        step and not anything after it. Overlay sizes, visibility, frame, and
        measures for surviving ids are kept. On failure the session is left
        unchanged.
        """
        entity_id = str(entity_id)
        if entity_id in self._face_specs:
            raise ValueError(f"{entity_id!r} is a scanned face; cannot edit here")
        idx = next(
            (i for i, s in enumerate(self._construct) if str(s.get("id")) == entity_id),
            None,
        )
        if idx is None:
            raise KeyError(f"{entity_id!r} is not a construct step")
        step = migrate_construct_step(dict(step))
        step["id"] = entity_id
        if not step.get("op"):
            raise ValueError("construct step needs op")
        old_op = str(self._construct[idx].get("op") or "")
        new_op = str(step.get("op") or "")
        if old_op != new_op:
            raise ValueError(
                f"cannot change op of {entity_id!r} from {old_op!r} to {new_op!r}"
            )
        allowed = self.operand_ids_before(entity_id)
        allowed.update(self.available_aligned_ids(before=allowed))
        ops = construct_operand_ids(step)
        if entity_id in ops:
            raise ValueError(f"{entity_id!r} cannot reference itself")
        bad = ops - allowed
        if bad:
            raise ValueError(
                "operand not available yet (must be a face or earlier "
                f"construct): {sorted(bad)}"
            )
        trial = copy.deepcopy(self)
        trial._construct[idx] = step
        trial._replay_construct()
        self._adopt(trial)

    def _replay_construct(self) -> list[str]:
        """Drop construct results and re-run ``_construct`` from scanned faces."""
        warnings: list[str] = []
        vis = dict(self.visible)
        display_mm = dict(self.display_mm)
        display_width = dict(self.display_width_mm)
        steps = [dict(s) for s in self._construct]
        face_ids = set(self._face_specs)
        for eid in list(self._store):
            if eid not in face_ids:
                self._store.pop(eid, None)
                self.visible.pop(eid, None)
                self.anchors.pop(eid, None)
                self.display_mm.pop(eid, None)
                self.display_width_mm.pop(eid, None)
        self._construct.clear()
        for step in steps:
            self.apply_step(step)
        for eid, shown in vis.items():
            if eid in self._store or is_aligned_id(eid):
                self.visible[eid] = shown
        self.display_mm = {k: v for k, v in display_mm.items() if k in self._store}
        self.display_width_mm = {
            k: v for k, v in display_width.items() if k in self._store
        }
        if self.frame_spec:
            try:
                _validate_frame_spec(self, self.frame_spec)
            except Exception as exc:
                warnings.append(f"dropped frame: {exc}")
                self.frame_spec = None
        kept: list[dict] = []
        for spec in self.measures:
            mid = str(spec.get("id") or "?")
            try:
                _validate_measure_spec(self, spec)
                kept.append(spec)
            except Exception as exc:
                warnings.append(f"dropped measure {mid!r}: {exc}")
        self.measures = kept
        self.replay_warnings = warnings
        return warnings

    def _adopt(self, other: "ReductionSession") -> None:
        self._store = other._store
        self._face_specs = other._face_specs
        self._construct = other._construct
        self.visible = other.visible
        self.anchors = other.anchors
        self.display_mm = other.display_mm
        self.display_width_mm = other.display_width_mm
        self.display_default_mm = other.display_default_mm
        self.frame_spec = other.frame_spec
        self.measures = other.measures
        self.replay_warnings = list(other.replay_warnings)

    def rename(self, old_id: str, new_id: str) -> str:
        """Rename an entity and rewrite every construct/record reference."""
        old_id = str(old_id)
        new_id = str(new_id).strip()
        if old_id not in self._store:
            raise KeyError(f"unknown id {old_id!r}")
        if not new_id:
            raise ValueError("id must not be empty")
        if any(ch.isspace() for ch in new_id):
            raise ValueError("id must not contain whitespace")
        if new_id == old_id:
            return old_id
        if is_aligned_id(new_id):
            raise ValueError(f"id {new_id!r} is reserved")
        if new_id in self._store:
            raise ValueError(f"id {new_id!r} already exists")
        self._store[new_id] = self._store.pop(old_id)
        if old_id in self._face_specs:
            self._face_specs[new_id] = self._face_specs.pop(old_id)
        if old_id in self.visible:
            self.visible[new_id] = self.visible.pop(old_id)
        if old_id in self.anchors:
            self.anchors[new_id] = self.anchors.pop(old_id)
        if old_id in self.display_mm:
            self.display_mm[new_id] = self.display_mm.pop(old_id)
        if old_id in self.display_width_mm:
            self.display_width_mm[new_id] = self.display_width_mm.pop(old_id)
        for step in self._construct:
            _rewrite_id_refs(step, old_id, new_id)
        for ent in self._store.values():
            _rewrite_id_refs(ent.record, old_id, new_id)
        if self.frame_spec:
            if self.frame_spec.get("axis") == old_id:
                self.frame_spec["axis"] = new_id
            if self.frame_spec.get("origin") == old_id:
                self.frame_spec["origin"] = new_id
            if self.frame_spec.get("yaw_line") == old_id:
                self.frame_spec["yaw_line"] = new_id
            if self.frame_spec.get("yaw_plane") == old_id:
                self.frame_spec["yaw_plane"] = new_id
        for spec in self.measures:
            _rewrite_id_refs(spec, old_id, new_id)
        return new_id

    def dependents(self, entity_id: str) -> list[str]:
        """Construct result ids that transitively use ``entity_id``."""
        entity_id = str(entity_id)
        doomed: set[str] = {entity_id}
        if entity_id in frame_ref_ids(self.frame_spec):
            for step in self._construct:
                sid = str(step.get("id", ""))
                if sid and (construct_operand_ids(step) & set(ALIGNED_ENTITY_IDS)):
                    doomed.add(sid)
        changed = True
        while changed:
            changed = False
            for step in self._construct:
                sid = str(step.get("id", ""))
                if not sid or sid in doomed:
                    continue
                if construct_operand_ids(step) & doomed:
                    doomed.add(sid)
                    changed = True
        return [sid for sid in self.ids() if sid in doomed and sid != entity_id]

    def remove(self, entity_id: str) -> list[str]:
        """Delete ``entity_id`` and anything built from it. Returns removed ids."""
        entity_id = str(entity_id)
        if entity_id not in self._store:
            raise KeyError(f"unknown id {entity_id!r}")
        doomed = {entity_id, *self.dependents(entity_id)}
        removed = [eid for eid in self.ids() if eid in doomed]
        self._construct = [
            s for s in self._construct if str(s.get("id", "")) not in doomed
        ]
        for eid in removed:
            self._store.pop(eid, None)
            self._face_specs.pop(eid, None)
            self.visible.pop(eid, None)
            self.anchors.pop(eid, None)
            self.display_mm.pop(eid, None)
            self.display_width_mm.pop(eid, None)
        if self.frame_spec:
            refs = {self.frame_spec.get("axis"), self.frame_spec.get("origin")}
            aligned_doomed: set[str] = set()
            if doomed & frame_ref_ids(self.frame_spec):
                aligned_doomed.update(ALIGNED_ENTITY_IDS)
            if doomed & refs:
                self.frame_spec = None
            elif self.frame_spec.get("yaw_line") in doomed:
                self.frame_spec.pop("yaw_line", None)
                self.frame_spec.pop("yaw_to", None)
            elif self.frame_spec.get("yaw_plane") in doomed:
                self.frame_spec.pop("yaw_plane", None)
                self.frame_spec.pop("yaw_to", None)
        else:
            aligned_doomed = set()
        self.measures = [
            m
            for m in self.measures
            if not (_measure_operand_ids(m) & (doomed | aligned_doomed))
        ]
        return removed
