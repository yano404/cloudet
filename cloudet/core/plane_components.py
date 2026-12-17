"""Project a pick onto a plane grid and select a connected component."""

import numpy as np

from cloudet.core.constants import GPU_CONNECTIVITY_MIN_POINTS


def device_grid_context(context, point_count):
    """Use device connectivity only at the common size threshold."""
    return context if context.name == "cupy" and point_count >= GPU_CONNECTIVITY_MIN_POINTS else None


def _scatter_cell_counts(cells_u, cells_v, shape, arrays):
    counts = arrays.zeros(shape, dtype=arrays.int64)
    arrays.add.at(counts, (cells_u, cells_v), 1)
    return counts


def bincount_grid_cells(cells_u, cells_v, shape, arrays):
    """Count host picker cells using its flat integer histogram."""
    return arrays.bincount(cells_u * shape[1] + cells_v, minlength=shape[0] * shape[1]).reshape(shape)


def plane_grid(points, axes, cell_mm, *, context=None, count_cells=_scatter_cell_counts):
    """Project the given point rows and return their grid, in the same order, on the host."""
    arrays = np if context is None else context.xp
    if context is not None:
        axes = tuple(arrays.asarray(axis, dtype=arrays.float64) for axis in axes)
    axis_u, axis_v = axes
    center = points.mean(axis=0)
    displacement = points - center
    projected_u = displacement @ axis_u
    projected_v = displacement @ axis_v
    del displacement
    lower_u = float(projected_u.min().item())
    lower_v = float(projected_v.min().item())
    cells_u = arrays.floor((projected_u - lower_u) / cell_mm).astype(arrays.int64)
    cells_v = arrays.floor((projected_v - lower_v) / cell_mm).astype(arrays.int64)
    shape = (int(cells_u.max().item()) + 1, int(cells_v.max().item()) + 1)
    counts = count_cells(cells_u, cells_v, shape, arrays)
    if context is not None:
        counts, center, cells_u, cells_v = map(context.asnumpy, (counts, center, cells_u, cells_v))
    return counts, center, cells_u, cells_v, lower_u, lower_v


def label_components(occupied: np.ndarray) -> np.ndarray:
    """Label four-connected cells, giving unoccupied cells label zero."""
    occupied = np.asarray(occupied, dtype=bool)
    if occupied.size == 0 or not occupied.any():
        return np.zeros(occupied.shape, dtype=np.int32)

    labels = np.where(
        occupied,
        np.arange(1, occupied.size + 1, dtype=np.int64).reshape(occupied.shape),
        0,
    )
    while True:
        neighbours = labels.copy()
        neighbours[1:, :] = np.maximum(neighbours[1:, :], labels[:-1, :])
        neighbours[:-1, :] = np.maximum(neighbours[:-1, :], labels[1:, :])
        neighbours[:, 1:] = np.maximum(neighbours[:, 1:], labels[:, :-1])
        neighbours[:, :-1] = np.maximum(neighbours[:, :-1], labels[:, 1:])
        neighbours[~occupied] = 0
        if np.array_equal(neighbours, labels):
            break
        labels = neighbours

    used_labels = np.unique(labels[occupied])
    remap = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    remap[used_labels] = np.arange(1, len(used_labels) + 1, dtype=np.int32)
    return remap[labels]


def plane_grid_cell(clicked, center, axes, cell_mm, minimum):
    """Project the clicked point onto the same grid as the inliers."""
    u, v = axes
    umin, vmin = minimum
    delta = np.asarray(clicked, dtype=np.float64) - center
    return int(np.floor((delta @ u - umin) / cell_mm)), int(np.floor((delta @ v - vmin) / cell_mm))


def select_main_component(counts, labels, clicked_cell) -> tuple[int, bool]:
    """Choose the clicked component or the largest, reporting a missed click."""
    if clicked_cell is not None:
        i, j = clicked_cell
        if 0 <= i < labels.shape[0] and 0 <= j < labels.shape[1] and (label := int(labels[i, j])):
            return label, False
    sizes = np.bincount(labels.ravel(), weights=counts.ravel())
    return int(np.argmax(sizes[1:])) + 1, clicked_cell is not None
