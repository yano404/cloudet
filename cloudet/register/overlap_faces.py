"""Group the ICP correspondences by surface and describe the directions they constrain.

Each scan is fitted independently in the shared grid. Smoothly connected cells form planes,
cylinders or unclassified surfaces. The points and information are read from the cached overlap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import cKDTree

from cloudet.register.constants import (
    OVERLAP_CELL_MM as CELL_MM,
    OVERLAP_CYLINDER_DEG as CYLINDER_DEG,
    OVERLAP_FACE_DEG as FACE_DEG,
    OVERLAP_GROW_DEG as GROW_DEG,
    OVERLAP_MIN_CELL_POINTS as MIN_CELL_POINTS,
    OVERLAP_MIN_SHARE as MIN_SHARE,
    OVERLAP_PLANAR_RMS_MM as PLANAR_RMS_MM,
    OVERLAP_PLANE_DEG as PLANE_DEG,
    OVERLAP_SPLIT_SPAN_MM as SPLIT_SPAN_MM,
)
from cloudet.data.constants import ICP_NORMAL_RADIUS_MM, ICP_ROBUST_K_MM, OVERLAP_RADIUS_MM
from cloudet.core.cylinder import Cylinder, refine_cylinder_geometric
from cloudet.core.se3 import transform_rows
from cloudet.core.local_planes import voxel_key
from cloudet.core.open3d_backend import load_open3d
from cloudet.core.plane_geometry import plane_uv_basis
__all__ = ["FacesFound", "LABELS", "OverlapFace", "OverlapFaceOptions", "cell_planes",
           "directions", "face_description", "face_direction", "face_hint",
           "icp_points", "named_faces", "overlap_faces"]

NULL_REL = 1e-12  # information below this share of the largest: a direction not held at all (1σ ∞)


@dataclass(frozen=True)
class OverlapFace:
    normal: tuple  # unit, the target's exported frame: a plane's normal; a cylinder's axis; a curved one's mean normal
    n_points: int
    centroid: tuple
    kind: str = "plane"  # plane | cylinder | curved (its shape not told)
    radius_mm: float | None = None  # a cylinder's
    axis_point: tuple | None = None  # a point on a cylinder's axis
    spread_deg: float = 0.0  # how far its cells' normals spread (about the plane's normal / out of the axis' plane)
    anchor: tuple | None = None  # one of its points (a label put there lies on the face)

    @property
    def axis(self) -> tuple:
        """Return the stored axis direction for a cylindrical face."""
        return self.normal


@dataclass(frozen=True)
class FacesFound:
    faces: list  # OverlapFace, most points first
    n_overlap: int  # the ICP's points (inliers)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # the ICP's points, the target's frame
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # each one's face (index), -1: on none
    n_correspondences: int = 0
    rms_um: float | None = None
    version: object = field(default_factory=object, init=False, repr=False, compare=False)


def icp_points(src_xyz, tgt_xyz, icp_transform, *, overlap_mm: float = OVERLAP_RADIUS_MM, robust_k_mm: float = ICP_ROBUST_K_MM,
               normal_radius_mm: float = ICP_NORMAL_RADIUS_MM):
    """The ICP's last step again: (inliers' source points placed in the target's frame, their target normals,
    their point-to-plane residuals, how many correspondences)."""
    open3d = load_open3d()
    target_points = np.asarray(tgt_xyz, float)
    placement = np.asarray(icp_transform, float)
    placed_source = transform_rows(placement, np.asarray(src_xyz, float))
    if len(target_points) == 0 or len(placed_source) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), 0
    distances, target_indices = cKDTree(target_points).query(placed_source, distance_upper_bound=overlap_mm)
    has_correspondence = np.isfinite(distances)
    target_cloud = open3d.geometry.PointCloud(open3d.utility.Vector3dVector(target_points - target_points.mean(axis=0)))
    target_cloud.estimate_normals(open3d.geometry.KDTreeSearchParamHybrid(radius=float(normal_radius_mm), max_nn=30))
    normals = np.asarray(target_cloud.normals)[target_indices[has_correspondence]]
    matched_source = placed_source[has_correspondence]
    difference = matched_source - target_points[target_indices[has_correspondence]]
    residuals = np.einsum("ij,ij->i", difference, normals)
    inliers = np.abs(residuals) <= robust_k_mm
    return matched_source[inliers], normals[inliers], residuals[inliers], int(has_correspondence.sum())


def cell_planes(pts, cell_mm: float = CELL_MM):
    """Per ``cell_mm`` cell of ``pts`` alone: (keys, centroid, normal, RMS about the plane, count)."""
    pts = np.asarray(pts, float)
    point_keys = voxel_key(np.floor(pts / cell_mm).astype(np.int64))
    keys, point_cells, counts = np.unique(point_keys, return_inverse=True, return_counts=True)
    cell_count = len(keys)
    coordinate_sums = np.stack([np.bincount(point_cells, pts[:, i], minlength=cell_count) for i in range(3)], axis=1)
    product_sums = np.zeros((cell_count, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            product_sums[:, a, b] = product_sums[:, b, a] = np.bincount(point_cells, pts[:, a] * pts[:, b], minlength=cell_count)
    centres = coordinate_sums / counts[:, None]
    covariance = product_sums / counts[:, None, None] - centres[:, :, None] * centres[:, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return keys, centres, eigenvectors[:, :, 0], np.sqrt(np.clip(eigenvalues[:, 0], 0, None)), counts


@dataclass(frozen=True)
class OverlapFaceOptions:
    """Set the spatial and angular thresholds for classifying overlap surfaces."""

    overlap_mm: float = OVERLAP_RADIUS_MM
    cell_mm: float = CELL_MM
    max_deg: float = FACE_DEG
    grow_deg: float = GROW_DEG
    plane_deg: float = PLANE_DEG
    cylinder_deg: float = CYLINDER_DEG


def overlap_faces(
    src_xyz,
    tgt_xyz,
    icp_transform,
    *,
    overlap_mm: float = OverlapFaceOptions.overlap_mm,
    cell_mm: float = OverlapFaceOptions.cell_mm,
    max_deg: float = OverlapFaceOptions.max_deg,
    grow_deg: float = OverlapFaceOptions.grow_deg,
    plane_deg: float = OverlapFaceOptions.plane_deg,
    cylinder_deg: float = OverlapFaceOptions.cylinder_deg,
    options: OverlapFaceOptions | None = None,
) -> FacesFound:
    """The ICP's points of the overlap (the target's frame) and their faces, most points first.

    The planar cells (each scan's points of the 10 mm cell alone planar, the two scans' planes within ``max_deg``)
    are joined to their neighbours (26) whose normals differ by no more than ``grow_deg``: a face grows over a
    smooth surface, a plane or a cylinder alike. Each face is then told: its cells' normals spread by no more than
    ``plane_deg`` about their mean → a plane; they all lie within ``cylinder_deg`` of one plane (⟂ one axis) → a
    cylinder (its axis and radius fitted to its points: :func:`cloudet.core.cylinder.refine_cylinder_geometric`);
    else a curved surface whose shape is not told."""
    if options is None:
        options = OverlapFaceOptions(
            overlap_mm=overlap_mm,
            cell_mm=cell_mm,
            max_deg=max_deg,
            grow_deg=grow_deg,
            plane_deg=plane_deg,
            cylinder_deg=cylinder_deg,
        )
    points, _normals, residuals, correspondences = icp_points(src_xyz, tgt_xyz, icp_transform, overlap_mm=options.overlap_mm)
    labels = np.full(len(points), -1, int)
    rms = float(np.sqrt(np.mean(residuals ** 2))) * 1e3 if len(residuals) else None
    if not len(points):
        return FacesFound([], 0, points, labels, correspondences, rms)
    grid = _make_grid(points, src_xyz, tgt_xyz, icp_transform, options.cell_mm, options.max_deg)
    faces = _separate_shapes(grid, points, options.cell_mm, options.grow_deg, options.plane_deg, options.cylinder_deg)
    faces.sort(key=lambda part: -part[1].n_points)
    labels_by_cell = np.full(len(grid.keys), -1, int)
    for rank, (members, _face) in enumerate(faces):
        labels_by_cell[members] = rank
    return FacesFound(
        [face for _, face in faces], len(points), points, labels_by_cell[grid.membership], correspondences, rms,
    )


@dataclass(frozen=True)
class _OverlapGrid:
    keys: np.ndarray
    coordinates: np.ndarray
    planar: np.ndarray
    normals: np.ndarray
    centers: np.ndarray
    counts: np.ndarray
    membership: np.ndarray


# Cover each pair of neighbouring cells once when traversing all members.
_NEIGHBOR_OFFSETS = [np.array(offset) for offset in ((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1)
                                                     for z in (-1, 0, 1)) if offset > (0, 0, 0)]


def _make_grid(points, source, target, transform, cell_mm, max_deg):
    """Fit both scans in the ICP cells and retain their shared planar support."""
    placement = np.asarray(transform, float)
    target_points = np.asarray(target, float)
    source_points = transform_rows(placement, np.asarray(source, float))
    point_coordinates = np.floor(points / cell_mm).astype(np.int64)
    point_keys = voxel_key(point_coordinates)
    cells, first_rows, point_cells, counts = np.unique(point_keys, return_index=True, return_inverse=True, return_counts=True)
    minimum_cosine = np.cos(np.radians(max_deg))
    fits = []
    # Each scan contributes its own points to the cells occupied by ICP inliers.
    for scan_points in (target_points, source_points):
        scan_keys = voxel_key(np.floor(scan_points / cell_mm).astype(np.int64))
        selected = np.isin(scan_keys, cells)
        fits.append(cell_planes(scan_points[selected], cell_mm) if selected.any() else None)
    n_cells = len(cells)
    planar = np.zeros(n_cells, bool)
    normals = np.zeros((n_cells, 3))
    centres = np.zeros((n_cells, 3))
    if fits[0] is not None and fits[1] is not None:
        target_rows = np.clip(np.searchsorted(fits[0][0], cells), 0, len(fits[0][0]) - 1)
        source_rows = np.clip(np.searchsorted(fits[1][0], cells), 0, len(fits[1][0]) - 1)
        has_both_scans = (fits[0][0][target_rows] == cells) & (fits[1][0][source_rows] == cells)
        target_normals, source_normals = fits[0][2][target_rows], fits[1][2][source_rows]
        planar = (has_both_scans & (fits[0][3][target_rows] <= PLANAR_RMS_MM) & (fits[1][3][source_rows] <= PLANAR_RMS_MM)
                  & (fits[0][4][target_rows] >= MIN_CELL_POINTS) & (fits[1][4][source_rows] >= MIN_CELL_POINTS)
                  & (np.abs(np.einsum("ij,ij->i", target_normals, source_normals)) >= minimum_cosine))
        normals, centres = target_normals, fits[0][1][target_rows]
    return _OverlapGrid(cells, point_coordinates[first_rows], planar, normals, centres, counts, point_cells)


def _connected_cells(grid, members, angle):
    """The connected parts of ``members`` (cell indices): neighbours (26) whose normals differ ≤ angle."""
    members = np.asarray(sorted(members), int)
    if not len(members):
        return []
    n_cells = len(grid.keys)
    in_group = np.zeros(n_cells, bool)
    in_group[members] = True
    parent = {int(i): int(i) for i in members}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    minimum_cosine = np.cos(np.radians(angle))
    for offset in _NEIGHBOR_OFFSETS:
        neighbor_keys = voxel_key(grid.coordinates[members] + offset)
        neighbor_indices = np.clip(np.searchsorted(grid.keys, neighbor_keys), 0, n_cells - 1)
        matched = (grid.keys[neighbor_indices] == neighbor_keys) & in_group[neighbor_indices]
        for i, j in zip(members[matched], neighbor_indices[matched]):
            if abs(float(grid.normals[i] @ grid.normals[j])) >= minimum_cosine:
                first_root, second_root = find(int(i)), find(int(j))
                if first_root != second_root:
                    parent[first_root] = second_root
    parts: dict = {}
    for i in members:
        parts.setdefault(find(int(i)), []).append(int(i))
    return [np.array(part, int) for part in parts.values()]


def _classify_surface(grid, points, members, plane_deg, cylinder_deg):
    weights = grid.counts[members].astype(float)
    normals = grid.normals[members]
    representative_normal = grid.normals[members[np.argmax(weights)]]
    aligned_normals = normals * np.sign(normals @ representative_normal)[:, None]
    normal_moments = (aligned_normals * weights[:, None]).T @ aligned_normals / weights.sum()
    eigenvalues, eigenvectors = np.linalg.eigh(normal_moments)  # ascending
    surface_points = points[np.isin(grid.membership, members)]
    anchor = tuple(surface_points[np.argmin(np.sum((surface_points - surface_points.mean(axis=0)) ** 2, axis=1))])
    point_count = int(weights.sum())
    spread_plane = float(np.degrees(np.arcsin(min(1.0, np.sqrt(max(eigenvalues[0] + eigenvalues[1], 0.0))))))
    spread_axis = float(np.degrees(np.arcsin(min(1.0, np.sqrt(max(eigenvalues[0], 0.0))))))
    if spread_plane <= plane_deg or len(members) < 3:
        return OverlapFace(
            tuple(eigenvectors[:, 2]), point_count, tuple(surface_points.mean(axis=0)), "plane",
            spread_deg=spread_plane, anchor=anchor,
        )
    if spread_axis <= cylinder_deg:
        cylinder = _fit_cylinder(surface_points, grid.centers[members], aligned_normals, eigenvectors[:, 0])
        if cylinder is not None:
            return OverlapFace(tuple(cylinder.direction), point_count, tuple(surface_points.mean(axis=0)), "cylinder",
                               radius_mm=float(cylinder.radius_mm), axis_point=tuple(cylinder.point),
                               spread_deg=spread_axis, anchor=anchor)
    return OverlapFace(
        tuple(eigenvectors[:, 2]), point_count, tuple(surface_points.mean(axis=0)), "curved",
        spread_deg=spread_plane, anchor=anchor,
    )


def _wide_plane(grid, members, normal, cell_mm) -> bool:
    """A plane part wide both ways in its plane (≥ SPLIT_SPAN_MM), not a strip of a curved surface."""
    unit_normal = np.asarray(normal, float)
    u, v = plane_uv_basis(unit_normal, normalized=True)
    centres = grid.centers[members]
    return min(float(np.ptp(centres @ u)), float(np.ptp(centres @ v))) + cell_mm >= SPLIT_SPAN_MM


def _separate_shapes(grid, points, cell_mm, grow_deg, plane_deg, cylinder_deg):
    # one face, one shape: a part grown over smooth turns that is no plane nor cylinder (walls joined by a
    # fillet, a plane tangent to a cylinder, planes a few degrees apart) is split again — its plane parts (grown
    # within plane_deg, wide both ways) taken out, the rest grown again and told on its own
    final = []
    for members in _connected_cells(grid, np.flatnonzero(grid.planar), grow_deg):
        surface = _classify_surface(grid, points, members, plane_deg, cylinder_deg)
        if surface.kind != "curved":
            final.append((members, surface))
            continue
        taken = []
        for section in _connected_cells(grid, members, plane_deg):
            part = _classify_surface(grid, points, section, plane_deg, cylinder_deg)
            if part.kind == "plane" and len(section) >= 3 and _wide_plane(grid, section, part.normal, cell_mm):
                final.append((section, part))
                taken.extend(section.tolist())
        rest = np.setdiff1d(members, np.array(taken, int))
        for remaining_part in _connected_cells(grid, rest, grow_deg):
            final.append((remaining_part, _classify_surface(grid, points, remaining_part, plane_deg, cylinder_deg)))
    return final


def _fit_cylinder(points, centres, normals, axis):
    """A cylinder through a face's points: the axis the cells' normals are ⟂ to, its point and radius from the
    cells' centres seen along the axis (a circle), refined on the points; None when it does not fit."""
    unit_axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u, v = plane_uv_basis(unit_axis, normalized=True)
    x, y = centres @ u, centres @ v
    design = np.c_[2 * x, 2 * y, np.ones_like(x)]
    try:
        (centre_x, centre_y, radius_term), *_ = np.linalg.lstsq(design, x ** 2 + y ** 2, rcond=None)
    except np.linalg.LinAlgError:
        return None
    squared_radius = radius_term + centre_x ** 2 + centre_y ** 2
    if not np.isfinite(squared_radius) or squared_radius <= 0:
        return None
    axis_point = centre_x * u + centre_y * v + (centres.mean(axis=0) @ unit_axis) * unit_axis
    try:
        cylinder = refine_cylinder_geometric(
            points, Cylinder(axis_point, unit_axis, 2 * float(np.sqrt(squared_radius))), max_points=20_000,
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(cylinder.radius_mm) or cylinder.radius_mm > 5000:
        return None
    if float(np.sqrt(np.mean(cylinder.residuals(points) ** 2))) > PLANAR_RMS_MM:  # e.g. two planes a few degrees apart
        return None
    return cylinder


def _t_information(information: np.ndarray, weight_scale: float) -> np.ndarray:
    """The translation information with the rotation marginalised (the overlap as the adjustment weighs it)."""
    weighted_information = np.asarray(information, float) * weight_scale
    rotation, cross, translation = weighted_information[:3, :3], weighted_information[:3, 3:], weighted_information[3:, 3:]
    return translation - cross.T @ np.linalg.pinv(rotation) @ cross


def _sigma_along(u, lam, vec) -> float:
    """1σ (µm) along ``u`` from the information's eigen-decomposition; ∞ when ``u`` has a part in a direction
    not held at all."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    held = lam > NULL_REL * max(float(lam.max()), 0.0)
    comp = vec.T @ u
    if np.any(np.abs(comp[~held]) > 1e-9):
        return float("inf")
    return float(np.sqrt(np.sum(comp[held] ** 2 / lam[held]))) * 1e3


def _set_name(st, labels) -> str:
    """A set of parallel faces: "face A", or "faces A·C" (one direction held by both)."""
    return f"face {labels[st[0]]}" if len(st) == 1 else "faces " + "·".join(labels[k] for k in st)


def _axis_hint(vector) -> str:
    direction = np.asarray(vector, float)
    axis = int(np.argmax(np.abs(direction)))
    component = direction[axis]
    return f"{'+' if component >= 0 else '-'}{'xyz'[axis]}" + ("" if abs(component) > 0.9 else f" ({abs(component):.2f})")


def _deg(c: float) -> float:
    return float(np.degrees(np.arccos(min(abs(c), 1.0))))


LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def face_hint(f: OverlapFace, R=None) -> str:
    """A face in words: "plane n ≈ +x", "cylinder axis ≈ +y, r 104 mm", "curved"."""
    R = np.eye(3) if R is None else np.asarray(R, float)[:3, :3]
    axis = R @ np.asarray(f.normal, float)
    if f.kind == "plane":
        return f"plane n ≈ {_axis_hint(axis)}"
    if f.kind == "cylinder":
        return f"cylinder axis ≈ {_axis_hint(axis)}, r {f.radius_mm:.0f} mm"
    return "curved (shape not told)"


def face_direction(face: OverlapFace, transform=None) -> str:
    """Describe the normal or cylinder axis for the selected overlap's table."""
    if face.kind not in ("plane", "cylinder"):
        return "—"
    rotation = np.eye(3) if transform is None else np.asarray(transform, float)[:3, :3]
    axis = _axis_hint(rotation @ np.asarray(face.normal, float)).replace("-", "−")
    return axis if face.kind == "plane" else f"axis {axis}"


def face_description(face: OverlapFace, transform=None) -> str:
    """Describe the shape and direction without using fitting notation."""
    direction = face_direction(face, transform)
    if face.kind == "plane":
        return f"plane with normal near {direction}"
    if face.kind == "cylinder":
        return f"cylinder, {direction}, radius {face.radius_mm:.0f} mm"
    return "curved surface"


def named_faces(found) -> list:
    """The faces shown (named A, B, …, coloured): those holding at least MIN_SHARE of the ICP's points."""
    total = max(found.n_overlap, 1)
    return [face for face in found.faces if face.n_points / total >= MIN_SHARE][:len(LABELS)]


def _sigma_across(axis, lam, vec) -> float:
    """The largest 1σ (µm) across a cylinder: over the directions ⟂ its axis."""
    unit_axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u, v = plane_uv_basis(unit_axis, normalized=True)
    return max(_sigma_along(np.cos(angle) * u + np.sin(angle) * v, lam, vec) for angle in np.linspace(0, np.pi, 36, endpoint=False))


def directions(information, weight_scale: float, found, *, to_world=None) -> dict:
    """Describe the supported directions and translation uncertainty of an overlap.

    Parallel planes support their normal and cylinders support directions
    across their axis. Use ``to_world`` to express direction hints in registered axes.
    """
    if not isinstance(found, FacesFound):
        found = FacesFound(list(found), sum(face.n_points for face in found))
    eigenvalues, eigenvectors = np.linalg.eigh(_t_information(information, weight_scale))
    held = eigenvalues > NULL_REL * max(float(eigenvalues.max()), 0.0)
    sigmas = sorted(
        float(np.sqrt(1.0 / eigenvalue)) * 1e3 if is_held else float("inf")
        for eigenvalue, is_held in zip(eigenvalues, held)
    )
    weak_direction = eigenvectors[:, int(np.argmin(eigenvalues))]  # the least information: the weakest (a null direction first)
    weak_sigma = sigmas[-1]
    total = max(found.n_overlap, 1)
    shown = named_faces(found)
    rotation = np.eye(3) if to_world is None else np.asarray(to_world, float)[:3, :3]
    face_rows = [(f"face {LABELS[k]}", face_hint(face, rotation), face.n_points / total) for k, face in enumerate(shown)]
    parallel_groups = _parallel_faces(shown)
    holds = []
    for group in parallel_groups:
        face = shown[group[0]]
        if face.kind == "plane":
            holds.append((_set_name(group, LABELS), _sigma_along(face.normal, eigenvalues, eigenvectors), "plane"))
        else:
            holds.append((_set_name(group, LABELS), _sigma_across(face.normal, eigenvalues, eigenvectors), "cylinder"))
    text = _weakest_hint(shown, parallel_groups, weak_direction, rotation)
    return {"faces": face_rows, "holds": holds, "weakest": (text, weak_sigma), "sigmas_um": tuple(sigmas),
            "n_overlap": found.n_overlap}


def _parallel_faces(shown):
    """Group planes and cylinders with parallel normals or axes, in display order."""
    minimum_cosine = np.cos(np.radians(FACE_DEG))
    groups: list[list[int]] = []
    for k, face in enumerate(shown):
        if face.kind == "curved":
            continue
        for group in groups:
            first_face = shown[group[0]]
            if (first_face.kind == face.kind
                    and abs(float(np.asarray(first_face.normal) @ np.asarray(face.normal))) >= minimum_cosine):
                group.append(k)
                break
        else:
            groups.append([k])
    return groups[:3]


def _weakest_hint(shown, sets, weak, rotation):
    """Describe the weakest direction relative to the overlap's fitted faces."""
    planes = [(np.asarray(shown[group[0]].normal), _set_name(group, LABELS)) for group in sets if shown[group[0]].kind == "plane"]
    cylinders = [(np.asarray(shown[group[0]].normal), _set_name(group, LABELS)) for group in sets if shown[group[0]].kind == "cylinder"]
    for axis, label in cylinders:  # along a cylinder's axis: nothing on it holds that way
        if abs(float(weak @ axis)) > 0.9:
            return f"along the axis of {label}"
    if not planes and not cylinders:
        return f"along ≈ {_axis_hint(rotation @ weak)} of the registered frame"
    if not planes:
        axis, label = cylinders[0]
        return f"{_deg(abs(float(weak @ axis))):.0f}° from the axis of {label}"
    normals = [normal for normal, _ in planes]
    names = [name for _, name in planes]
    dots = [abs(float(weak @ normal)) for normal in normals]
    closest = int(np.argmax(dots))
    if dots[closest] > 0.9:
        return f"near the normal of {names[closest]}"
    if len(normals) >= 2:
        intersection = np.cross(normals[0], normals[1])
        magnitude = np.linalg.norm(intersection)
        if magnitude > 0.3 and abs(float(weak @ intersection / magnitude)) > 0.9:
            return f"along the line where {names[0]} and {names[1]} meet"
    if all(dot < 0.3 for dot in dots):
        return f"along {names[0]}" if len(normals) == 1 else "along all the planes"
    if len(normals) == 1:
        return f"{_deg(dots[0]):.0f}° from the normal of {names[0]}"
    return "across the planes (" + ", ".join(f"{_deg(dot):.0f}° from the normal of {name}"
                                            for dot, name in zip(dots, names)) + ")"
