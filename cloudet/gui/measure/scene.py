"""Compose the Measure scene from its current scan view and independent marks."""

from dataclasses import dataclass, replace
from enum import Enum, auto

from cloudet.gui.common.scene_content import CloudMark, LabelledPoint, PHOTO_MARK_COLOUR, SELECTED_PHOTO_MARK_COLOUR


REVIEW_POINT_SIZE = 4  # Show coverage without obscuring the surrounding scan.
REVIEW_CONTEXT_COLOUR = "#dedfe4"  # Keep the unselected cloud as context for the measured region.
SCAN_CONTEXT_COLOUR = "#d4d7db"  # Scans are context for the measured objects.


class SceneItemKind(Enum):
    """The actions a click in the Measure scene can request."""

    FACE = auto()
    PHOTO = auto()
    MARK_PLANE = auto()
    INSPECTION_PART = auto()
    QUANTITY = auto()
    EXPORT_MARK = auto()


@dataclass(frozen=True)
class SceneItem:
    """A named operand or source in the current scene."""

    kind: SceneItemKind
    identity: str
    plane_id: int | None = None


@dataclass(frozen=True)
class ReviewMarks:
    """The selected support in 3D and its corresponding marks on the residual map."""

    clouds: tuple = ()
    points: tuple = ()
    section: tuple | None = None
    photo_marks: tuple = ()


def review_marks(residuals, source, selected_point, to_display, scan_colour):
    """Show the same scan or photo observations in both residual and placed plots."""
    if residuals is None:
        return ReviewMarks()
    if source is not None and source.scan is not None:
        points = residuals.scan_points.get(source.index)
        if points is None:
            return ReviewMarks()
        colour = scan_colour(source.scan)
        cloud = CloudMark(source.index, to_display(points.xyz), colour, REVIEW_POINT_SIZE, front=True)
        return ReviewMarks(clouds=(cloud,), section=(points, colour))
    names = [point.name for point in source.comparison.points] if source is not None else []
    if selected_point is not None and selected_point not in names:
        names.append(selected_point)
    labels, photo_marks = [], []
    for name in names:
        points = residuals.photo_points.get(name)
        if points is None:
            continue
        selected = name == selected_point
        colour = SELECTED_PHOTO_MARK_COLOUR if selected else PHOTO_MARK_COLOUR
        labels.append(LabelledPoint(name, to_display(points.xyz[0]), colour, name if selected else "",
                                    size=7 if selected else 4, symbol="circle", front=True))
        photo_marks.append((points.uv[0], colour))
    return ReviewMarks(points=tuple(labels), photo_marks=tuple(photo_marks))


def compose_scene(scans, catalogue, review, inspection, assembly, *, can_pick_faces,
                  on_pick, on_context, on_region, on_escape):
    """Upload only the marks returned by each part of the current selection."""
    faces = catalogue.targets if can_pick_faces else ()
    targets = (*faces, *inspection.targets, *assembly.targets)
    context = REVIEW_CONTEXT_COLOUR if review.clouds or review.points else SCAN_CONTEXT_COLOUR
    return replace(scans, clouds=review.clouds, points=(*review.points, *catalogue.points, *inspection.points, *assembly.points),
                   strokes=(*catalogue.strokes, *inspection.strokes, *assembly.strokes),
                   meshes=(*catalogue.meshes, *inspection.meshes, *assembly.meshes), arrows=tuple(assembly.arrows),
                   targets=targets, on_pick=on_pick if targets else None, on_context=on_context,
                   on_region=on_region, on_escape=on_escape, uniform_scan_colour=context)
