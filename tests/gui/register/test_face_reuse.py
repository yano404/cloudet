"""Check that a selected overlap still has the point files used to find it."""

from dataclasses import replace

import pytest

from cloudet.data.scans import load_scans, resolve_cloud_path, save_scans
from cloudet.gui.common.errors import UserError
from tests.gui.register.test_overlap_review_view import reviewed_overlap
from tests.support.adjustment_window_testbed import adjusted, project, qapp, walls


@pytest.mark.rendering
def test_rejects_changed_cloud_pointer(reviewed_overlap):
    window, _ = reviewed_overlap
    positions = window.register_panes.scans_tab
    root = window.project_state.view.root
    scans = load_scans(root)
    current = scans.get(positions.look_result.source)
    replacement = root / "replacement.ply"
    replacement.write_bytes(resolve_cloud_path(root, current).read_bytes())
    scans.scans = [replace(scan, cloud=replacement.name) if scan.id == current.id else scan for scan in scans]
    save_scans(root, scans)

    with pytest.raises(UserError, match="scan files changed"):
        positions.review_face(0, "joint")
