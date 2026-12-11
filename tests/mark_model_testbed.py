"""Group-edit models and saved scan records for tests."""

from __future__ import annotations

import numpy as np
from cloudet.mark.group_model import Group, ProjectModel
from support import InMemoryRepository


def group(gid: int, name: str | None = None, n: int = 3, fit=None) -> Group:
    return Group(id=gid, name=name or f"G{gid}", indices=np.arange(gid, gid + n), fit=fit)


def fit_record(n_planes: int = 1, n_circles: int = 0) -> dict:
    return {
        "planes": [{"plane_index": k, "normal": [0.0, 0.0, 1.0], "d": float(k)} for k in range(n_planes)],
        "circles": [
            {"circle_index": k, "center": [k, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "diameter_mm": 20.32}
            for k in range(n_circles)
        ],
    }


def group_model(**scans) -> tuple[ProjectModel, InMemoryRepository]:
    repo = InMemoryRepository({sid: tuple(gs) for sid, gs in scans.items()})
    return ProjectModel(repo), repo
