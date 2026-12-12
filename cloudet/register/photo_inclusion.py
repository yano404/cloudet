"""Exclude selected photogrammetry points and their sticker pairs together."""

from dataclasses import dataclass, replace

from cloudet.data.files import project_writer
from cloudet.data.photo_edits import set_point_use
from cloudet.data.photo_matches import load_matches, matches_path, save_matches
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.project_updates import project_update
from cloudet.register.matching import change_match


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
        with project_writer(root):
            matches = load_matches(root)
            current = _selected_pairs(matches, self.saved)
            if current != self.pairs_after:
                raise ValueError("The selected sticker pairs changed after this edit.")
            revised = _restore_pairs(matches, self.pairs_before, self.pairs_after)
            paths = (photogrammetry_path(root), matches_path(root)) if revised is not matches else (photogrammetry_path(root),)
            with project_update(root, paths):
                set_point_use(root, {name: point.use for name, point in self.previous.items()}, expected_points=self.saved)
                if revised is not matches:
                    save_matches(root, revised)


def exclude_points_and_pairs(root, names, *, expected_version):
    """Publish the exclusion as one edit and retain its inverse."""
    with project_writer(root):
        matches = load_matches(root)
        revised = matches
        for pair in _selected_pairs(matches, names):
            if not pair.excluded:
                revised = change_match(revised, "exclude", pair.photo, marker=pair.marker,
                                       reason="Photogrammetry point left out")
        paths = (photogrammetry_path(root), matches_path(root)) if revised is not matches else (photogrammetry_path(root),)
        with project_update(root, paths):
            previous, saved = set_point_use(root, dict.fromkeys(names, False), expected_version=expected_version)
            if revised is not matches:
                save_matches(root, revised)
        return PhotoExclusion(previous, saved, _selected_pairs(matches, names), _selected_pairs(revised, names))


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
