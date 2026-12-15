"""Draw the measured faces and the guides used before they are found."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.object_faces import qualified_face_name
from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.face_regions import FACE_OUTLINE_WIDTH, MARK_GUIDE_COLOUR, UNASSIGNED_COLOUR, face_regions
from cloudet.gui.common.scene_content import LabelledPoint, PickTarget, SELECTED_PHOTO_MARK_COLOUR, Stroke
from cloudet.gui.measure.scene import SceneItem, SceneItemKind
from cloudet.core.plane_outline import outline


FACE_ANCHOR_SIZE = 5  # Fallback point for a measurement without a scan outline.
PHOTO_POINT_SIZE = 6  # Show photo points clearly even without a fitted face.


@dataclass(frozen=True)
class FaceScene:
    """Scene inputs for the common renderer's points, outlines and click targets."""

    strokes: tuple = ()
    points: tuple = ()
    meshes: tuple = ()
    targets: tuple = ()


@dataclass(frozen=True)
class _FacePresentation:
    """Share the same name, colour and selection across a face's marks."""

    identity: str
    title: str
    colour: str
    active: bool


def face_marks(objects, record, search, shown_scans, selected, to_display, *, only=None, selected_photos=None, historical=False):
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
        presentation = _FacePresentation(
            identity,
            qualified_face_name(None if owner is None else owner.name, face.name),
            object_colour(owner.id, object_ids) if owner is not None else UNASSIGNED_COLOUR,
            identity == selected,
        )
        sources = [source for source in value.get("sources", ())
                   if source.get("scan") is None or source["scan"] in shown]
        polygons = [source["outline_xyz_mm"] for source in sources if "outline_xyz_mm" in source]
        chart = value.get("chart") if sources else None
        photo = {name: photos[name] for name in face.photo if name in photos and name not in face.excluded_photo}
        if not historical and (preview := search.outlines(identity, shown)):
            polygons = preview
        fitted = bool(polygons)
        if not polygons and len(photo) > 1:
            polygons = [outline(np.array(list(photo.values())))]
        target = SceneItem(SceneItemKind.FACE, identity)
        stroke, fill, clicks = face_regions(
            identity, target, presentation.title, polygons, presentation.colour, presentation.active,
            to_display, fitted=fitted,
        )
        outlines.extend(stroke)
        meshes.extend(fill)
        targets.extend(clicks)
        points.extend(_face_points(presentation, chart, value, polygons, photo, to_display))
        if selected_photos is not None and (presentation.active or chart is None):
            _selectable_photos(photo, identity, selected_photos, to_display, points, targets)
        if not polygons and chart is not None:
            target = SceneItem(SceneItemKind.FACE, identity)
            targets.append(PickTarget(target, to_display(np.asarray(chart["origin_xyz_mm"]))[None],
                                      tooltip=presentation.title))
    if selected is not None and not historical:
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


def _selectable_photos(photo, face, selected, to_display, points, targets):
    for name, point in photo.items():
        xyz = to_display(point)
        target = SceneItem(SceneItemKind.PHOTO, name)
        targets.append(PickTarget(target, xyz[None], priority=1, tooltip=name, region_selectable=True))
        if name in selected:
            points.append(LabelledPoint(("selected face photo", face, name), xyz, SELECTED_PHOTO_MARK_COLOUR, "",
                                        size=PHOTO_POINT_SIZE + 2, symbol="circle", front=True))


def _face_points(presentation, chart, value, polygons, photo, to_display):
    points = []
    if photo and (presentation.active or chart is None):
        for name, point in photo.items():
            points.append(LabelledPoint(
                ("face", presentation.identity, name), to_display(point), presentation.colour,
                name if presentation.active else "", size=PHOTO_POINT_SIZE, symbol="circle", front=True,
            ))
    if chart is not None:
        centre = np.asarray(value.get("anchor_xyz_mm", chart["origin_xyz_mm"]))
    elif polygons:
        centre = np.asarray(polygons[0]).mean(axis=0)
    else:
        return points
    if presentation.active or not polygons:
        points.append(LabelledPoint(
            ("face", presentation.identity), to_display(centre), presentation.colour,
            presentation.title if presentation.active else "", size=FACE_ANCHOR_SIZE, symbol="circle", front=True,
        ))
    return points
