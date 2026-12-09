"""Construct preview."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np
from cloudet.measure.geometry import Line
from cloudet.core.plane import Plane
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudet.measure.reduction_session import ReductionSession


@dataclass(frozen=True)
class ConstructPreview:
    """Dry-run result of one construct step (for GUI preview / tests)."""

    entity_id: str
    kind: str
    plane: Plane | None = None
    line: Line | None = None
    point: np.ndarray | None = None
    anchor: np.ndarray | None = None
    overlay_mm: float = 200.0
    overlay_width_mm: float = 1.0
    segment_ends: tuple[np.ndarray, np.ndarray] | None = None


def preview_construct_step(session: ReductionSession, step: dict) -> ConstructPreview:
    """Execute ``step`` on a session copy; return geometry without mutating ``session``."""
    step = dict(step)
    entity_id = str(step.get("id") or "")
    if not entity_id:
        raise ValueError("construct step needs id")
    trial = copy.deepcopy(session)
    if entity_id in trial.ids():
        raise ValueError(f"preview id {entity_id!r} already exists")
    trial.apply_step(step)
    kind = trial.kind_of(entity_id)
    anchor = trial.anchors.get(entity_id)
    anchor_arr = None if anchor is None else np.asarray(anchor, dtype=np.float64)
    if kind == "plane":
        return ConstructPreview(
            entity_id=entity_id,
            kind=kind,
            plane=trial.plane(entity_id),
            anchor=anchor_arr,
            overlay_mm=trial.overlay_mm(entity_id),
        )
    if kind == "line":
        return ConstructPreview(
            entity_id=entity_id,
            kind=kind,
            line=trial.line(entity_id),
            anchor=anchor_arr,
            overlay_mm=trial.overlay_mm(entity_id),
            overlay_width_mm=trial.overlay_width_mm(entity_id),
        )
    if kind == "point":
        rec = trial.record_of(entity_id)
        ends = rec.get("ends")
        segment_ends = None
        if isinstance(ends, list) and len(ends) == 2:
            segment_ends = (
                np.asarray(ends[0], dtype=np.float64).reshape(3),
                np.asarray(ends[1], dtype=np.float64).reshape(3),
            )
        return ConstructPreview(
            entity_id=entity_id,
            kind=kind,
            point=trial.point(entity_id),
            anchor=anchor_arr if anchor_arr is not None else trial.point(entity_id),
            overlay_mm=trial.overlay_mm(entity_id),
            overlay_width_mm=trial.overlay_width_mm(entity_id),
            segment_ends=segment_ends,
        )
    raise ValueError(f"unknown preview kind {kind!r}")
