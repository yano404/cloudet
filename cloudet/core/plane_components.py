"""Project a pick onto a plane grid and select a connected component."""

import numpy as np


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
