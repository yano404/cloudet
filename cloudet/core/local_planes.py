"""Fit local planes to the points of adjacent voxels."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.voxel_index import group_voxels, voxel_coordinates


_NEIGHBOURS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T


@dataclass(frozen=True)
class VoxelMoments:
    """Cell means relative to a nearby point, with scatter about each mean."""

    anchors: np.ndarray
    counts: np.ndarray
    means: np.ndarray
    scatter: np.ndarray


def fit_voxel_moments(moments: VoxelMoments):
    """Return plane centres, unoriented normals and RMS from centred scatter."""
    eigenvalues, eigenvectors = np.linalg.eigh(moments.scatter / moments.counts[:, None, None])
    return moments.anchors + moments.means, eigenvectors[:, :, 0], np.sqrt(np.clip(eigenvalues[:, 0], 0, None))


def voxel_coordinate_moments(points: np.ndarray, point_cells: np.ndarray, first_points: np.ndarray) -> VoxelMoments:
    """Accumulate each occupied cell in coordinates relative to one of its points."""
    anchors = np.asarray(points[first_points], dtype=np.float64)
    counts = np.bincount(point_cells, minlength=len(anchors))
    offsets = [np.asarray(points[:, axis], dtype=np.float64) - anchors[point_cells, axis] for axis in range(3)]
    means = np.stack([np.bincount(point_cells, axis, minlength=len(anchors)) / counts for axis in offsets], axis=1)
    for axis, coordinates in enumerate(offsets):
        coordinates -= means[point_cells, axis]
    scatter = np.zeros((len(anchors), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            products = np.bincount(point_cells, offsets[i] * offsets[j], minlength=len(anchors))
            scatter[:, i, j] = scatter[:, j, i] = products
    return VoxelMoments(anchors, counts, means, scatter)


def neighbourhood_moments(cells: VoxelMoments, find_neighbours) -> VoxelMoments:
    """Combine each cell with its neighbours, keeping the original cell's anchor."""
    counts, means, scatter = cells.counts.copy(), cells.means.copy(), cells.scatter.copy()
    for offset in _NEIGHBOURS:
        if not offset.any():
            continue
        neighbours = find_neighbours(offset)
        targets = np.flatnonzero(neighbours >= 0)
        if not len(targets):
            continue
        sources = neighbours[targets]
        previous_counts = counts[targets]
        counts[targets] += cells.counts[sources]
        weights = cells.counts[sources] / counts[targets]
        # Translate by the difference of nearby anchors before comparing the means.
        delta = cells.anchors[sources] - cells.anchors[targets] + cells.means[sources] - means[targets]
        means[targets] += weights[:, None] * delta
        weight = (previous_counts * weights)[:, None, None]
        scatter[targets] += cells.scatter[sources] + weight * (delta[:, :, None] * delta[:, None, :])
    return VoxelMoments(cells.anchors, counts, means, scatter)


def local_planes(points: np.ndarray, local_mm: float, min_points: int, max_rms_mm: float):
    """Fit each occupied voxel and its neighbours, then test whether it is planar."""
    groups = group_voxels(voxel_coordinates(points, local_mm))
    cells = voxel_coordinate_moments(points, groups.membership, groups.first_rows)
    moments = neighbourhood_moments(cells, groups.index.adjacent)
    centres, normals, rms = fit_voxel_moments(moments)
    largest_component = np.argmax(np.abs(normals), axis=1)
    normals *= np.sign(normals[np.arange(len(centres)), largest_component])[:, None]
    planar = (moments.counts >= min_points) & (rms <= max_rms_mm)
    return groups, centres, normals, planar
