"""Preserve cones saved by another window during a sticker export."""

from __future__ import annotations

import pytest

from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.mark.sticker_export import ExportPreviewChanged, StickerExportOptions, StickerRecording
from tests.support.overlap_testbed import project, project_with_cones


def _other_window_saves_a_cone(root):
    markers = load_markers(root)
    cone = Observation("b", "T7", (7.0, 7.0, 7.0))
    save_markers(root, MarkerSet(markers.observations + [cone], sigma_mm=markers.sigma_mm))


def test_stale_export_keeps_new_cones(project, tmp_path):
    """Stale export preserves cones saved meanwhile."""
    root, _ = project_with_cones(project, tmp_path)
    recording = StickerRecording(root)
    preview = recording.preview(["a", "b"], StickerExportOptions(20.32, False, 0.1))
    _other_window_saves_a_cone(root)

    with pytest.raises(ExportPreviewChanged, match="changed while preparing"):
        recording.publish(preview)
    assert "T7" in {obs.marker for obs in load_markers(root).observations}


def test_publish_keeps_preview_cones(project, tmp_path):
    """Publish preserves cones in the preview."""
    root, _ = project_with_cones(project, tmp_path)
    before = load_markers(root).observations
    recording = StickerRecording(root)

    recording.publish(recording.preview(["a", "b"], StickerExportOptions(20.32, False, 0.1)))

    assert load_markers(root).observations == before
