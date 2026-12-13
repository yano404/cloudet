"""Draw and select the same cells used by a measured face's patch edit."""

from functools import partial

import numpy as np
from pyvista import PolyData

from cloudet.gui.common.scene_content import MeshMark, PickTarget
from cloudet.gui.measure.face_marks import FaceScene


PART_COLOUR = "#a84d12"  # The part identified separately from the rest of a face.
PART_OUTLINE_WIDTH = 3  # Screen pixels.


def patch_scene(target, patch, frame, to_display):
    """Use the observed cell edges for drawing and the same mask for clicking."""
    corners = np.array([[u, v] for u in (patch.u_edges[0], patch.u_edges[-1])
                        for v in (patch.v_edges[0], patch.v_edges[-1])])
    quad = to_display(frame.to_world(corners[[0, 2, 3, 1]]))
    basis = to_display(frame.to_world(np.array([[0., 0.], [1., 0.], [0., 1.]])))
    contains = partial(_in_patch, patch, basis[0], basis[1:] - basis[0])
    edges = to_display(frame.to_world(_boundary_edges(patch))).reshape(-1, 3)
    if not len(edges):
        return FaceScene()
    mesh = PolyData(edges, lines=np.column_stack(
        (np.full(len(edges) // 2, 2), np.arange(len(edges)).reshape(-1, 2))
    ).ravel())
    outline = MeshMark(("inspection boundary", target.identity), mesh, PART_COLOUR, width=PART_OUTLINE_WIDTH, front=True)
    click = PickTarget(target, quad, filled=True, priority=1, tooltip="Part to inspect", contains_world=contains)
    return FaceScene(meshes=(outline,), targets=(click,))


def _in_patch(patch, origin, axes, point):
    local = (point - origin) @ axes.T
    return bool(patch.contains(local[None])[0])


def _boundary_edges(patch):
    padded = np.pad(patch.cells, 1)
    across_u = np.argwhere(padded[1:, 1:-1] != padded[:-1, 1:-1])
    across_v = np.argwhere(padded[1:-1, 1:] != padded[1:-1, :-1])
    starts = np.vstack((across_u, across_v))
    ends = np.vstack((across_u + (0, 1), across_v + (1, 0)))
    vertices = np.stack((starts, ends), axis=1)
    return np.stack((patch.u_edges[vertices[..., 0]], patch.v_edges[vertices[..., 1]]), axis=-1)
