"""Fit local planes to the points of adjacent voxels."""

import numpy as np


_NEIGHBOURS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T
_VOXEL_KEY_MULTIPLIER = 1_000_003  # Separate the three integer coordinates in a searchable key.


def voxel_key(indices: np.ndarray) -> np.ndarray:
    """Pack three integer grid coordinates into a sortable voxel key."""
    return (indices[..., 0] * _VOXEL_KEY_MULTIPLIER + indices[..., 1]) * _VOXEL_KEY_MULTIPLIER + indices[..., 2]


def fit_voxel_moments(counts, sums, products):
    """Return plane centres, unoriented normals and RMS from neighbourhood moments."""
    centres = sums / counts[:, None]
    covariance = products / counts[:, None, None] - centres[:, :, None] * centres[:, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return centres, eigenvectors[:, :, 0], np.sqrt(np.clip(eigenvalues[:, 0], 0, None))


def voxel_coordinate_moments(points: np.ndarray, point_cells: np.ndarray, cell_count: int):
    """Accumulate each voxel's coordinate sums and products for a plane fit."""
    coordinate_sums = np.stack([np.bincount(point_cells, points[:, axis], minlength=cell_count)
                                for axis in range(3)], axis=1)
    coordinate_products = np.zeros((cell_count, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            products = np.bincount(point_cells, points[:, i] * points[:, j], minlength=cell_count)
            coordinate_products[:, i, j] = coordinate_products[:, j, i] = products
    return coordinate_sums, coordinate_products


def local_planes(points: np.ndarray, local_mm: float, min_points: int, max_rms_mm: float):
    """Fit each occupied voxel and its neighbours, then test whether it is planar."""
    indices = np.floor(points / local_mm).astype(np.int64)
    point_keys = voxel_key(indices)
    keys, first_points, point_cells = np.unique(point_keys, return_index=True, return_inverse=True)
    cell_count = len(keys)
    cell_counts = np.bincount(point_cells, minlength=cell_count).astype(np.float64)
    cell_sums, cell_products = voxel_coordinate_moments(points, point_cells, cell_count)
    occupied = indices[first_points]
    counts = np.zeros(cell_count)
    sums = np.zeros((cell_count, 3))
    product_sums = np.zeros((cell_count, 3, 3))
    for offset in _NEIGHBOURS:
        nearby_keys = voxel_key(occupied + offset)
        positions = np.clip(np.searchsorted(keys, nearby_keys), 0, cell_count - 1)
        exists = keys[positions] == nearby_keys
        counts[exists] += cell_counts[positions[exists]]
        sums[exists] += cell_sums[positions[exists]]
        product_sums[exists] += cell_products[positions[exists]]
    centres, normals, rms = fit_voxel_moments(counts, sums, product_sums)
    largest_component = np.argmax(np.abs(normals), axis=1)
    normals *= np.sign(normals[np.arange(cell_count), largest_component])[:, None]
    planar = (counts >= min_points) & (rms <= max_rms_mm)
    return keys, centres, normals, planar
