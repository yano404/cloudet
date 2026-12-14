"""Exclude selected photogrammetry points and their sticker pairs together."""

from dataclasses import asdict, dataclass, replace
from functools import partial

from cloudet.data.files import project_writer
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.operation_updates import record_operation, record_operation_undo
from cloudet.data.photo_matches import MatchPair, photo_coordinate_tuple
from cloudet.data.photogrammetry import PhotoPoint, load_photogrammetry
from cloudet.register.matching import change_match, publish_pair_edit


def is_photo_exclusion(operation):
    """Recognize an exclusion whose points and pairs can be restored."""
    return operation.kind == "register.photo.exclude" and "points_before" in operation.values


@dataclass(frozen=True)
class PhotoExclusionUndo:
    """Restore only the points and pairs recorded in one exclusion."""

    operation_id: str

    def __call__(self, root):
        with project_writer(root):
            history = read_operation_history(root) or OperationHistory()
            reversal = record_operation_undo(history, self.operation_id, is_photo_exclusion)
            values = history.through(self.operation_id).operations[-1].values
            previous = {row["name"]: PhotoPoint(**row) for row in values["points_before"]}
            saved = {name: replace(point, use=False) for name, point in previous.items()}
            before = tuple(_pair_from_row(row) for row in values["pairs_before"])
            after = tuple(_pair_from_row(row) for row in values["pairs_after"])
            use = {name: point.use for name, point in previous.items()}
            restore = partial(_restore_selected_pairs, saved, before, after)
            publish_pair_edit(root, restore, photo_use=use, expected_points=saved, operation=reversal)


def _pair_from_row(row):
    coordinates = row["photo_xyz"]
    return MatchPair(**{**row, "photo_xyz": None if coordinates is None else photo_coordinate_tuple(coordinates)})


def _restore_selected_pairs(saved, before, after, matches):
    if _selected_pairs(matches, saved) != after:
        raise ValueError("The selected sticker pairs changed after this edit.")
    return _restore_pairs(matches, before, after)


def exclude_points_and_pairs(root, names, *, expected_version):
    """Publish the exclusion as one edit and return its saved inverse if changed."""
    use = dict.fromkeys(names, False)
    with project_writer(root):
        points = load_photogrammetry(root)
        selected = {point.name: point for point in points.points if point.name in use} if points is not None else {}
        if not any(point.use for point in selected.values()):
            return None
        entry = record_operation("register.photo.exclude", targets=tuple(f"photo:{name}" for name in use),
                                 values={"use": use, "points_before": [asdict(point) for point in selected.values()]})

        def add_pairs(before, after):
            return replace(entry, values={**entry.values,
                                          "pairs_before": [asdict(pair) for pair in _selected_pairs(before, selected)],
                                          "pairs_after": [asdict(pair) for pair in _selected_pairs(after, selected)]})

        publish_pair_edit(root, partial(_exclude_pairs, use), photo_use=use, expected_photo_version=expected_version,
                          expected_points=selected, operation=add_pairs)
        return PhotoExclusionUndo(entry.identity)


def _exclude_pairs(names, matches):
    revised = matches
    for pair in _selected_pairs(matches, names):
        if not pair.excluded:
            revised = change_match(revised, "exclude", pair.photo, marker=pair.marker,
                                   reason="Photogrammetry point left out")
    return revised


def _selected_pairs(matches, names):
    return () if matches is None else tuple(pair for pair in matches.pairs if pair.photo in names)


def _restore_pairs(matches, before, after):
    if before == after:
        return matches
    pristine = {(pair.photo, pair.marker): pair for pair in before}
    restored = matches
    for pair in after:
        original = pristine[pair.photo, pair.marker]
        if original != pair:
            restored = change_match(restored, "include", pair.photo, marker=pair.marker,
                                    reason="Undo leaving out the point")
    pairs = [pristine.get((pair.photo, pair.marker), pair) for pair in restored.pairs]
    return replace(restored, pairs=pairs)
