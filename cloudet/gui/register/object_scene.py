"""Display the object catalogue and its Mark planes in registered coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from cloudet.core.plane_outline import outline
from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.face_regions import MARK_GUIDE_COLOUR, UNASSIGNED_COLOUR, face_regions
from cloudet.data.object_faces import qualified_face_name
from cloudet.gui.common.scene_content import LabelledPoint, PickTarget, REGISTERED_CAPTION_PREFIX, SceneContent


SCAN_CONTEXT_COLOUR = "#d4d7db"  # Scans sit behind the objects being assigned.
PHOTO_SELECTION_COLOUR = "#2463a0"  # Highlight points the operator has selected for an edit.


class ObjectTargetKind(Enum):
    """Catalogue items that can be indicated in the placed view."""

    FACE = auto()
    MARK = auto()
    PHOTO = auto()
    STICKER = auto()


@dataclass(frozen=True)
class ObjectTarget:
    """A face, Mark plane, photo point or sticker."""

    kind: ObjectTargetKind
    identity: object


def link_counts(links):
    """Count the distinct scans of the Mark planes of each face."""
    scans = defaultdict(set)
    for (scan, _), face in links.items():
        scans[face].add(scan)
    return {face: len(values) for face, values in scans.items()}


def catalogue_scene(browser, scans, selection, photos, *, on_pick, on_context, on_region, fit, on_escape=None,
                    photo_frame=False, guides=None):
    """Compose the shared outlines, photo markers and targets for catalogue actions."""
    objects = browser.objects
    visible = set(scans)
    coordinates = browser.placed_photo
    if photo_frame and browser.photo is not None:
        coordinates = {point.name: np.asarray(point.xyz) for point in browser.photo.points}
    elif browser.pairing is not None:
        coordinates = browser.pairing.photo
    strokes, meshes, targets = [], [], []
    polygons = defaultdict(list)
    for guide in browser.guides if guides is None else guides:
        if guide.scan in visible:
            polygons[browser.mark_links.get(guide.key)].append(guide)
    colours = tuple(owner.id for owner in objects.objects)
    for owner, face in objects.faces():
        colour = object_colour(owner.id, colours) if owner is not None else UNASSIGNED_COLOUR
        guides = polygons[face.id]
        title = qualified_face_name(None if owner is None else owner.name, face.name)
        active = face.id == selection
        if guides:
            for guide in guides:
                target = ObjectTarget(ObjectTargetKind.MARK, guide.key)
                drawn = face_regions(guide.key, target, title, (guide.outline,), colour, active, np.asarray, fitted=True)
                _extend(drawn, strokes, meshes, targets)
        else:
            points = [coordinates[name] for name in face.photo if name in coordinates]
            if len(points) >= 2:
                target = ObjectTarget(ObjectTargetKind.FACE, face.id)
                drawn = face_regions(face.id, target, title, (outline(np.asarray(points)),), colour, active,
                                     np.asarray, fitted=False)
                _extend(drawn, strokes, meshes, targets)
    for guide in polygons[None]:
        target = ObjectTarget(ObjectTargetKind.MARK, guide.key)
        drawn = face_regions(guide.key, target, "Unlinked Mark plane", (guide.outline,), MARK_GUIDE_COLOUR,
                             False, np.asarray, fitted=False, open_actions=True)
        _extend(drawn, strokes, meshes, targets)
    points, photo_targets = _photo_marks(coordinates, objects, selection, photos)
    targets.extend(photo_targets)
    label = ("Photogrammetry coordinates" if photo_frame else
             "Mark planes in their object's colour · grey dashed: not linked")
    return SceneContent(scans=tuple(scans), points=points, strokes=tuple(strokes), meshes=tuple(meshes),
                        targets=tuple(targets), on_pick=on_pick, on_context=on_context, on_region=on_region,
                        on_escape=on_escape,
                        label=label, fit=fit,
                        uniform_scan_colour=SCAN_CONTEXT_COLOUR,
                        caption_prefix="" if photo_frame else REGISTERED_CAPTION_PREFIX)


def _extend(drawn, strokes, meshes, targets):
    for destination, values in zip((strokes, meshes, targets), drawn):
        destination.extend(values)


def _photo_marks(coordinates, objects, selection, photos):
    active = set(objects.face(selection).photo) if selection is not None else set()
    points, targets = [], []
    for name, position in coordinates.items():
        selected = name in photos
        colour = PHOTO_SELECTION_COLOUR if selected or name in active else "#222222"
        symbol = "circle" if selected or name in active else "filled_circle"
        points.append(LabelledPoint(("photo", name), position, colour, name if selected else "", symbol=symbol,
                                    front=True, size=7 if selected or name in active else 4))
        targets.append(PickTarget(ObjectTarget(ObjectTargetKind.PHOTO, name), position[None],
                                  priority=1, tooltip=name, region_selectable=True))
    return tuple(points), tuple(targets)
