"""Display the object catalogue and its Mark planes in registered coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from cloudet.core.plane_outline import outline
from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.face_regions import MARK_GUIDE_COLOUR, UNASSIGNED_COLOUR, face_regions
from cloudet.gui.common.scene_content import CameraFit, LabelledPoint, PickTarget, SceneContent


SCAN_CONTEXT_COLOUR = "#d4d7db"  # Scans sit behind the objects being assigned.
PHOTO_SELECTION_COLOUR = "#2463a0"  # Highlight points the operator has selected for an edit.


class ObjectTargetKind(Enum):
    """Catalogue items that can be indicated in the placed view."""

    FACE = auto()
    MARK = auto()
    PHOTO = auto()


@dataclass(frozen=True)
class ObjectTarget:
    """A face, one Mark plane, or one photo point."""

    kind: ObjectTargetKind
    identity: object


def face_title(objects, face_id):
    """Name the face in its object's scope."""
    face, owner = objects.face(face_id), objects.owner(face_id)
    return face.name if owner is None else f"{owner.name} › {face.name}"


def link_counts(links):
    """Count the distinct scans of the Mark planes of each face."""
    scans = defaultdict(set)
    for (scan, _), face in links.items():
        scans[face].add(scan)
    return {face: len(values) for face, values in scans.items()}


def catalogue_scene(browser, scans, selection, photos, *, on_pick, on_context, fit, destination=None):
    """Compose the shared outlines, photo markers and targets for catalogue actions."""
    objects = browser.objects
    visible = set(scans)
    strokes, meshes, targets = [], [], []
    polygons = defaultdict(list)
    for guide in browser.guides:
        if guide.scan in visible:
            polygons[browser.mark_links.get(guide.key)].append(guide)
    colours = tuple(owner.id for owner in objects.objects)
    for owner, face in objects.faces():
        colour = object_colour(owner.id, colours) if owner is not None else UNASSIGNED_COLOUR
        guides = polygons[face.id]
        title = face_title(objects, face.id)
        active = face.id in (selection, destination)
        if guides:
            for guide in guides:
                kind = ObjectTargetKind.FACE if destination is not None else ObjectTargetKind.MARK
                key = face.id if kind is ObjectTargetKind.FACE else guide.key
                target = ObjectTarget(kind, key)
                drawn = face_regions(guide.key, target, title, (guide.outline,), colour, active, np.asarray, fitted=True)
                _extend(drawn, strokes, meshes, targets)
        else:
            points = [browser.placed_photo[name] for name in face.photo if name in browser.placed_photo]
            if len(points) >= 2:
                target = ObjectTarget(ObjectTargetKind.FACE, face.id)
                drawn = face_regions(face.id, target, title, (outline(np.asarray(points)),), colour, active,
                                     np.asarray, fitted=False)
                _extend(drawn, strokes, meshes, targets)
    for guide in polygons[None]:
        target = ObjectTarget(ObjectTargetKind.MARK, guide.key)
        drawn = face_regions(guide.key, target, "Unlinked Mark plane", (guide.outline,), MARK_GUIDE_COLOUR,
                             False, np.asarray, fitted=False, open_actions=destination is None)
        _extend(drawn, strokes, meshes, targets)
    points, photo_targets = _photo_marks(browser, selection, photos)
    targets.extend(photo_targets)
    label = "Mark planes in their object's colour · grey dashed: not linked"
    if photos:
        label = f"{len(photos)} photogrammetry points selected"
    return SceneContent(scans=tuple(scans), points=points, strokes=tuple(strokes), meshes=tuple(meshes),
                        targets=tuple(targets), on_pick=on_pick, on_context=on_context, label=label, fit=fit,
                        uniform_scan_colour=SCAN_CONTEXT_COLOUR)


def _extend(drawn, strokes, meshes, targets):
    for destination, values in zip((strokes, meshes, targets), drawn):
        destination.extend(values)


def _photo_marks(browser, selection, photos):
    active = set(browser.objects.face(selection).photo) if selection is not None else set()
    points, targets = [], []
    for name, position in browser.placed_photo.items():
        selected = name in photos
        colour = PHOTO_SELECTION_COLOUR if selected or name in active else "#222222"
        symbol = "circle" if selected or name in active else "filled_circle"
        points.append(LabelledPoint(("photo", name), position, colour, name if selected else "", symbol=symbol,
                                    front=True, size=7 if selected or name in active else 4))
        targets.append(PickTarget(ObjectTarget(ObjectTargetKind.PHOTO, name), position[None], priority=1, tooltip=name))
    return tuple(points), tuple(targets)
