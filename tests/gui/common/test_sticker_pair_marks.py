"""Check the length threshold on the 3D marks without opening a window."""

import numpy as np

from cloudet.gui.common.scene_content import SceneContent
from cloudet.gui.register.sticker_pair_scene import LINK_COLOUR, LONG_LINK_COLOUR, pair_scene
from cloudet.register.match_layout import MatchLayout, PairSegment


def test_red_only_above_one_mm():
    """Only distances above one millimetre are red."""
    photo = {name: np.zeros(3) for name in ("below", "at", "above")}
    stickers = {name: np.array([distance, 0., 0.])
                for name, distance in (("below", 0.99), ("at", 1.), ("above", 1.01))}
    segments = {name: PairSegment(name, name, point, stickers[name]) for name, point in photo.items()}
    layout = MatchLayout(photo, stickers, segments, frozenset(photo), {})

    scene = pair_scene(SceneContent(), layout, photo, (), None)

    colours = {stroke.key[1]: stroke.colour for stroke in scene.strokes}
    assert colours == {"below": LINK_COLOUR, "at": LINK_COLOUR, "above": LONG_LINK_COLOUR}
