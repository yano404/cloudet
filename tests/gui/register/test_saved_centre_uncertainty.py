"""Keep the saved pose on screen when its centre uncertainty is unavailable."""

from types import SimpleNamespace

from PySide6.QtWidgets import QWidget

from cloudet.data.registration_files import covariance_path
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.project_state import ProjectState
from cloudet.gui.register.summary import SummaryPanel
from tests.support.reference_testbed import saved_reference_project


class RegisterHost(QWidget):
    def __init__(self):
        super().__init__()
        self.project_state = ProjectState()
        self.files = ProjectFiles(self)
        self.workspace = "register"
        self.registration = SimpleNamespace(adjust=None, check=None, busy=lambda: False, check_target=lambda: None)
        self.register_panes = SimpleNamespace(precheck=SimpleNamespace(result=None))

    def guard(self, run):
        return run()

    def status(self, *_args, **_kwargs):
        pass


def test_saved_centre_uncertainty_disappears_and_returns_on_reload(tmp_path, qtbot):
    root = saved_reference_project(tmp_path, match_stickers=False)
    covariance = covariance_path(root)
    original = covariance.read_bytes()
    window = RegisterHost()
    qtbot.addWidget(window)
    try:
        assert window.files.open_project(root)
        summary = SummaryPanel(window, lambda: None)
        fit = summary.cards["overall_fit"]
        summary.fill()
        initial = fit.text()
        adjustment = window.project_state.view.adjustment_id
        assert "largest uncertainty" in initial and "χ²/dof" in initial

        covariance.unlink()
        window.files.refresh_from_disk(precheck=False)
        summary.fill()
        assert window.project_state.view.adjustment_id == adjustment
        assert "χ²/dof" in fit.text() and "Centre uncertainty unavailable" in fit.text()
        assert "largest uncertainty" not in fit.text()
        assert not window.files.read_problem()

        covariance.write_bytes(original)
        window.files.refresh_from_disk(precheck=False)
        summary.fill()
        assert fit.text() == initial
        assert "covariance.npz" not in window.project_state.view.read_problems
    finally:
        window.files.presence.close()
        window.project_state.close()
