"""Exclude selected photogrammetry points and their sticker pairs together."""

from dataclasses import dataclass, replace

from functools import partial

from cloudet.register.matching import change_match, publish_pair_edit


@dataclass(frozen=True)
class PhotoExclusion:
    """Point and pair records before and after one exclusion."""

    previous: dict
    saved: dict
    pairs_before: tuple
    pairs_after: tuple

    @property
    def changed(self):
        """Whether the operation changed any point or pair."""
        return self.previous != self.saved or self.pairs_before != self.pairs_after

    def undo(self, root):
        """Restore only the points and pairs belonging to this edit."""
        def restore(matches):
            current = _selected_pairs(matches, self.saved)
            if current != self.pairs_after:
                raise ValueError("The selected sticker pairs changed after this edit.")
            return _restore_pairs(matches, self.pairs_before, self.pairs_after)

        publish_pair_edit(root, restore, photo_use={name: point.use for name, point in self.previous.items()},
                          expected_points=self.saved)


def exclude_points_and_pairs(root, names, *, expected_version):
    """Publish the exclusion as one edit and retain its inverse."""
    photo_use = dict.fromkeys(names, False)
    edit = publish_pair_edit(root, partial(_exclude_pairs, photo_use), photo_use=photo_use,
                             expected_photo_version=expected_version)
    return PhotoExclusion(edit.previous_points, edit.points, _selected_pairs(edit.previous_matches, photo_use),
                          _selected_pairs(edit.matches, photo_use))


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
