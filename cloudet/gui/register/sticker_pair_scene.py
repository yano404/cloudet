"""Draw the selected face's photogrammetry-to-sticker evidence."""

from dataclasses import replace

import numpy as np

from cloudet.gui.common.scene_content import LabelledPoint, PickTarget, Stroke
from cloudet.gui.register.object_scene import ObjectTarget, ObjectTargetKind
from cloudet.register.match_layout import LONG_PAIR_MM


PHOTO_COLOUR = "#212121"
STICKER_COLOUR = "#2863c4"
LONG_LINK_COLOUR = "#ae2a21"
LINK_COLOUR = "#686868"
ACTIVE_POINT_COLOUR = "#a52578"
# Screen radius in pixels for the two kinds of measurement.
PAIR_MARK_RADIUS = 5
PHOTO_MARK_RADIUS = 3
SELECTED_PAIR_MARK_RADIUS = 8
# Retain nearby context and space for the symbols around a close pair (mm).
MINIMUM_PAIR_VIEW_HALF_MM = 8.0
PAIR_VIEW_MARGIN = 1.3


def pair_description(summary):
    """Report how many pairs are visible and their longest distance."""
    noun = "pair" if summary.count == 1 else "pairs"
    if not summary.count:
        return "0 pairs"
    return f"{summary.count} {noun} · max {summary.maximum_mm:.2f} mm"


def pair_view_bounds(layout, names, minimum_half_mm=MINIMUM_PAIR_VIEW_HALF_MM):
    """Centre a view on the given measurements and the other ends of their pairs."""
    positions = [layout.photo[name] for name in names if name in layout.photo]
    positions.extend(layout.segments[name].second for name in names if name in layout.segments)
    if not positions:
        return None
    points = np.asarray(positions)
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2, max(minimum_half_mm, float((high - low).max()) * PAIR_VIEW_MARGIN / 2)


def pair_scene(scene, layout, names, selected, armed):
    """Add true correspondence lengths while retaining the Objects scene and its gestures."""
    points, stickers, targets, strokes = [], [], [], list(scene.strokes)
    targets.extend(target for target in scene.targets if target.key.kind is not ObjectTargetKind.PHOTO)
    visible = layout.photo.keys() & set(names)
    for name in sorted(visible):
        position = layout.photo[name]
        active = name in selected
        if active:
            points.append(LabelledPoint(("photo selection", name), position, ACTIVE_POINT_COLOUR, "",
                                        size=SELECTED_PAIR_MARK_RADIUS, symbol="circle", front=True))
        points.append(LabelledPoint(("photo", name), position, PHOTO_COLOUR, name if active else "",
                                    size=PHOTO_MARK_RADIUS, symbol="filled_box", front=True))
        targets.append(PickTarget(ObjectTarget(ObjectTargetKind.PHOTO, name), position[None],
                                  priority=1, tooltip=name, region_selectable=True))
        segment = layout.segments.get(name)
        if segment is not None:
            _add_segment(points, strokes, segment, active)
    paired = layout.paired_stickers
    for name, position in layout.stickers.items():
        active = armed in layout.segments and layout.segments[armed].sticker == name
        symbol = "filled_circle" if name in paired else "circle"
        stickers.append(LabelledPoint(("sticker", name), position, STICKER_COLOUR, "",
                                    size=SELECTED_PAIR_MARK_RADIUS if active else PAIR_MARK_RADIUS,
                                    symbol=symbol, front=True))
        if armed is not None and layout.can_pair(armed, name):
            targets.append(PickTarget(ObjectTarget(ObjectTargetKind.STICKER, name), position[None], priority=0,
                                      tooltip=f"{name} · unmatched sticker"))
    label = f"■ photo · ● paired · ○ unpaired · red: > {LONG_PAIR_MM:g} mm · click photo, then ○"
    marks = stickers + points if armed is None else points + stickers
    return replace(scene, points=tuple(marks), strokes=tuple(strokes), targets=tuple(targets), label=label)


def _add_segment(points, strokes, pair, active):
    distance = pair.distance_mm
    colour = LONG_LINK_COLOUR if distance > LONG_PAIR_MM else LINK_COLOUR
    strokes.append(Stroke(("pair", pair.photo), np.stack((pair.first, pair.second)), colour,
                          2.8 if active else 1.8, front=True))
    if active or distance > LONG_PAIR_MM:
        points.append(LabelledPoint(("pair distance", pair.photo), (pair.first + pair.second) / 2,
                                    colour, f"{distance:.2f} mm", symbol="label", front=True, label_offset=(5, -16)))
