"""Mark's writes of markers.json (Save, Export markers…) only over the cones its table was made from (newgui_2
part 4): the new window may save reference points meanwhile, and they must not be overwritten."""

from __future__ import annotations

import pytest

from overlap_testbed import project_with_cones, project
from photo_testbed import qapp  # noqa: F401 - fixtures


pytestmark = pytest.mark.rendering


def _other_window_saves_a_cone(root):
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    ms = load_markers(root)
    save_markers(root, MarkerSet(ms.observations + [Observation("b", "T7", (7.0, 7.0, 7.0))], sigma_mm=ms.sigma_mm))


def test_save_in_mark_writes_the_cones_of_the_file_and_refuses_after_a_change_meanwhile(qapp, project, tmp_path,  # noqa: F811
                                                                                     monkeypatch):
    from cloudet.data.markers import load_markers
    from cloudet.gui.common.errors import UserError

    root, _ = project_with_cones(project, tmp_path)
    from cloudet.gui.window import ProjectWindow

    window = ProjectWindow(root)
    try:
        window.set_workspace("mark")
        panel = window.mark_page.stickers
        panel._write_markers()  # nothing changed meanwhile: written (the same cones)
        rows, merged = panel._prepare_export()
        _other_window_saves_a_cone(root)
        monkeypatch.setattr(panel, "_prepare_export", lambda: (rows, merged))  # the table made before the change
        with pytest.raises(UserError, match="changed while preparing"):
            panel._write_markers()
        assert "T7" in {o.marker for o in load_markers(root).observations}
    finally:
        window.close()
