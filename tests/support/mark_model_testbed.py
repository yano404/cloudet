"""PlaneRegion-edit models and saved scan records for tests."""

from __future__ import annotations

import numpy as np
from cloudet.mark.plane_model import PlaneRegion, ProjectModel
from tests.support.project_records import InMemoryRepository


def plane_region(plane_id: int, name: str | None = None, n: int = 3, fit=None) -> PlaneRegion:
    return PlaneRegion(id=plane_id, name=name or f"p{plane_id}", indices=np.arange(plane_id, plane_id + n), fit=fit)


def fit_record(n_planes: int = 1, n_circles: int = 0) -> dict:
    return {
        "plane": {"normal": [0.0, 0.0, 1.0], "d": 0.0} if n_planes else None,
        "circles": [
            {"circle_index": k, "center": [k, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
            for k in range(n_circles)
        ],
    }


def plane_model(**scans) -> tuple[ProjectModel, InMemoryRepository]:
    repo = InMemoryRepository({sid: tuple(gs) for sid, gs in scans.items()})
    return ProjectModel(repo), repo
