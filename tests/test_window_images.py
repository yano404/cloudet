"""Compare offscreen window images against the baseline's observed variation."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


SCENES = (
    "mark-open", "mark-face", "mark-circle", "mark-detect", "mark-markers", "mark-settings",
    "register-objects", "register-positions", "register-solutions", "register-settings",
    "register-observations", "register-precheck", "register-review", "register-compare", "register-adjust",
)


def read_image(path):
    """Read RGB values without unsigned subtraction wraparound."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def read_manifest(path):
    """Index image evidence by its window scene."""
    return {row["scene"]: row for line in path.read_text().splitlines() if (row := json.loads(line))}


def test_images_match_observed_variation():
    """WN-014

    Offscreen images match the observed variation.
    """
    reference_path = os.environ.get("PYTEST_REFERENCE_IMAGES")
    candidate_path = os.environ.get("PYTEST_CANDIDATE_IMAGES")
    if reference_path is None or candidate_path is None:
        pytest.skip("This comparison needs both offscreen image manifests")
    reference = read_manifest(Path(reference_path))
    candidate = read_manifest(Path(candidate_path))
    required = {f"{mode}-{scene}" for mode in ("normal", "maximized") for scene in SCENES}
    assert candidate.keys() == reference.keys() == required
    for name, baseline in reference.items():
        current = candidate[name]
        assert "unavailable" not in baseline and "unavailable" not in current, name
        assert baseline["vtk"] == current["vtk"] == ["captured", "captured"], name
        first = read_image(Path(baseline["first"]))
        repeat = read_image(Path(baseline["repeat"]))
        shown = read_image(Path(current["first"]))
        assert first.shape == repeat.shape == shown.shape, name
        expected = np.abs(first - repeat)
        actual = np.abs(first - shown)
        assert actual.mean() <= expected.mean(), name
        assert actual.max() <= expected.max(), name
        assert np.count_nonzero(actual.max(axis=2)) <= np.count_nonzero(expected.max(axis=2)), name
