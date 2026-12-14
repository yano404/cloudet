"""Show a historical Measure state without changing the open project's data."""

import pytest

from cloudet.gui.common.errors import UserError
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_measure_assembly import fitted
from tests.support.register_testbed import open_window


@pytest.mark.rendering
def test_previous_row_shows_its_own_face(qtbot, fitted):
    root, _, _ = fitted
    edit_objects(root, "rename face", "left", "Boundary", authored="measure")
    edit_objects(root, "rename face", "left", "Working face", authored="measure")

    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        page.timeline.table.selectRow(0)
        qtbot.waitUntil(lambda: page.timeline.preview is not None, timeout=30_000)
        assert page.objects.face("left").name == "Boundary"
        with pytest.raises(UserError, match="latest Timeline row"):
            window.files.require_editable()

        page.timeline.table.selectRow(1)

        assert page.objects.face("left").name == "Working face"
