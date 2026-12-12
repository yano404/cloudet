"""Draw the measured faces and the guides used before they are found."""

from dataclasses import dataclass

import numpy as np
from pyvista import PolyData

from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.scene_content import LabelledPoint, MeshMark, PickTarget, Stroke
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.measure.face_guides import outline


UNASSIGNED_COLOUR = "#555c68"  # Unassigned faces do not have an object colour.
MARK_GUIDE_COLOUR = "#535a65"  # A plane available for an explicit assignment.
FACE_OUTLINE_WIDTH = 2  # Source extents in screen pixels.
SELECTED_OUTLINE_WIDTH = 4  # Make the selected face distinct from nearby faces.
FACE_ANCHOR_SIZE = 5  # Fallback point for a measurement without a scan outline.
PHOTO_POINT_SIZE = 6  # Show photo points clearly even without a fitted face.
FACE_FILL_OPACITY = 0.32  # Keep the scan surface visible below the assigned region.


@dataclass(frozen=True)
class FaceScene:
    """Scene inputs for the common renderer's points, outlines and click targets."""

    strokes: tuple = ()
    points: tuple = ()
    meshes: tuple = ()
    targets: tuple = ()


def _add_face_region(identity, title, polygons, colour, selected, to_display, *, fitted):
    strokes, meshes, targets = [], [], []
    width = SELECTED_OUTLINE_WIDTH if selected else FACE_OUTLINE_WIDTH
    for index, polygon in enumerate(polygons):
        vertices = to_display(np.asarray(polygon))
        if len(vertices) < 2:
            continue
        key = (identity, index)
        closed = len(vertices) > 2
        strokes.append(Stroke(key, vertices, colour, width, front=True, closed=closed, dashed=not fitted))
        target = SceneItem(SceneItemKind.FACE, identity)
        targets.append(PickTarget(target, vertices, connected=True, filled=closed, priority=2, tooltip=title))
        if closed and fitted:
            mesh = PolyData(vertices, faces=np.r_[len(vertices), np.arange(len(vertices))])
            meshes.append(MeshMark(key, mesh, colour, opacity=FACE_FILL_OPACITY, front=True))
    return strokes, meshes, targets


def face_marks(objects, record, search, shown_scans, selected, to_display, *, only=None):
    """Show fitted footprints in object colours and photo guides on unfitted faces."""
    outlines, points, meshes, targets = [], [], [], []
    shown = set(shown_scans)
    saved = record.body["faces"] if record is not None and record.is_current else {}
    object_ids = tuple(owner.id for owner in objects.objects)
    photos = search.guides.photos
    for owner, face in objects.faces():
        identity = face.id
        if only is not None and identity != only:
            continue
        value = saved.get(identity, {})
        active = identity == selected
        title = f"{owner.name} › {face.name}" if owner is not None else face.name
        colour = object_colour(owner.id, object_ids) if owner is not None else UNASSIGNED_COLOUR
        sources = [source for source in value.get("sources", ())
                   if source.get("scan") is None or source["scan"] in shown]
        polygons = [source["outline_xyz_mm"] for source in sources if "outline_xyz_mm" in source]
        chart = value.get("chart") if sources else None
        photo = {name: photos[name] for name in face.photo if name in photos and name not in face.excluded_photo}
        if preview := search.outlines(identity, shown):
            polygons = preview
        fitted = bool(polygons)
        if not polygons and len(photo) > 1:
            polygons = [outline(np.array(list(photo.values())))]
        stroke, fill, clicks = _add_face_region(identity, title, polygons, colour, active, to_display, fitted=fitted)
        outlines.extend(stroke)
        meshes.extend(fill)
        targets.extend(clicks)
        points.extend(_face_points(face, owner, active, chart, value, polygons, photo, colour, to_display))
        if not polygons and chart is not None:
            target = SceneItem(SceneItemKind.FACE, identity)
            targets.append(PickTarget(target, to_display(np.asarray(chart["origin_xyz_mm"]))[None], tooltip=title))
    if selected is not None:
        for guide in search.guides.marks:
            if guide.scan not in shown:
                continue
            key = ("mark plane", *guide.key)
            contour = to_display(guide.outline)
            outlines.append(Stroke(key, contour, MARK_GUIDE_COLOUR, FACE_OUTLINE_WIDTH, front=True,
                                   closed=len(contour) > 2, dashed=True))
            points_on_edge = np.vstack((contour, contour[0])) if len(contour) > 2 else contour
            target = SceneItem(SceneItemKind.MARK_PLANE, guide.scan, guide.plane_id)
            targets.append(PickTarget(target, points_on_edge, connected=True,
                                      tooltip=f"{guide.scan} › {guide.title} · Mark plane"))
    return FaceScene(tuple(outlines), tuple(points), tuple(meshes), tuple(targets))


def _face_points(face, owner, active, chart, value, polygons, photo, colour, to_display):
    points = []
    if photo and (active or chart is None):
        for name, point in photo.items():
            points.append(LabelledPoint(("face", face.id, name), to_display(point), colour, name if active else "",
                                        size=PHOTO_POINT_SIZE, symbol="circle", front=True))
    if chart is not None:
        centre = np.asarray(value.get("anchor_xyz_mm", chart["origin_xyz_mm"]))
    elif polygons:
        centre = np.asarray(polygons[0]).mean(axis=0)
    else:
        return points
    if active or not polygons:
        title = f"{owner.name} › {face.name}" if owner is not None else face.name
        points.append(LabelledPoint(("face", face.id), to_display(centre), colour, title if active else "",
                                    size=FACE_ANCHOR_SIZE, symbol="circle", front=True))
    return points
