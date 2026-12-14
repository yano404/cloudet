"""Exclude selected photogrammetry points and their sticker pairs together."""

from dataclasses import replace
from functools import partial

from cloudet.data.operations.operation_updates import record_operation
from cloudet.register.matching import change_match, publish_pair_edit


def _restore_exclusion(previous, saved, pairs_before, pairs_after, root):
    """Restore only the points and pairs belonging to this edit."""
    def restore(matches):
        current = _selected_pairs(matches, saved)
        if current != pairs_after:
            raise ValueError("The selected sticker pairs changed after this edit.")
        return _restore_pairs(matches, pairs_before, pairs_after)

    use = {name: point.use for name, point in previous.items()}
    operation = record_operation("register.photo.undo_exclusion", targets=tuple(f"photo:{name}" for name in use),
                                 values={"use": use})
    publish_pair_edit(root, restore, photo_use=use, expected_points=saved, operation=operation)


def exclude_points_and_pairs(root, names, *, expected_version):
    """Publish the exclusion as one edit and return its inverse if changed."""
    photo_use = dict.fromkeys(names, False)
    operation = record_operation("register.photo.exclude", targets=tuple(f"photo:{name}" for name in photo_use),
                                 values={"use": photo_use})
    edit = publish_pair_edit(root, partial(_exclude_pairs, photo_use), photo_use=photo_use,
                             expected_photo_version=expected_version, operation=operation)
    pairs_before = _selected_pairs(edit.previous_matches, photo_use)
    pairs_after = _selected_pairs(edit.matches, photo_use)
    if edit.previous_points == edit.points and pairs_before == pairs_after:
        return None
    return partial(_restore_exclusion, edit.previous_points, edit.points, pairs_before, pairs_after)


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
