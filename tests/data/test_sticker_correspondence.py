"""Keep the name and the exact measurement as separate matches."""

from dataclasses import replace

from cloudet.data.sticker_correspondence import StickerPoint, correspond_stickers


def test_refit_matches_name_only():
    original = StickerPoint("scan", (0, 0, 0), ("scan", 1, 2), saved_name="Reference")
    fitted = StickerPoint("scan", (0, 0, 0.02), ("scan", 3, 1), radius_mm=10, saved_name="Reference")

    matches = correspond_stickers([original], [fitted])

    assert (matches.previous_name_rows, matches.previous_measurement_rows) == ({0: 0}, {})


def test_ambiguous_label_is_not_carried():
    original = StickerPoint("scan", (0, 0, 0), ("scan", 1, 2), saved_name="Reference")
    other = replace(original, xyz=(0, 0, 0.03), circle_key=("scan", 2, 0))
    fitted = StickerPoint("scan", (0, 0, 0.02), ("scan", 3, 1), radius_mm=10, saved_name="Reference")

    matches = correspond_stickers([original, other], [fitted])

    assert matches.previous_name_rows == {}
