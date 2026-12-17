"""Keep the saved pose on screen when its centre uncertainty is unavailable."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QWidget

from cloudet.data import pose_files
from cloudet.data.files import FileVersion
from cloudet.data.markers import load_markers, save_markers
from cloudet.data.registration_files import ACTIVE_SOLUTION, covariance_path, transforms_path
from cloudet.data.solution_catalogue import keep_in_use
from cloudet.gui import registration_read
from cloudet.gui.common import render_surface
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.project_state import ProjectState
from cloudet.gui.register.summary import SummaryPanel
from cloudet.register.results import adjust_project
from tests.support.reference_testbed import saved_reference_project
from tests.support.register_testbed import basic_project, open_window
from tests.support.window_actions import wait_for_result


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


@pytest.fixture
def covariance_reads(monkeypatch):
    def no_render_view(*_args, **_kwargs):
        raise OSError("3D unavailable")

    read_bytes = pose_files.read_bytes
    attempts, failures = Counter(), Counter()

    def read(path):
        if path.suffix == ".npz":
            attempts[path] += 1
            if failures[path]:
                failures[path] -= 1
                raise OSError("Could not read the covariance")
        return read_bytes(path)

    monkeypatch.setattr(render_surface, "create_render_view", no_render_view)
    monkeypatch.setattr(pose_files, "read_bytes", read)
    return attempts, failures


def _record_versions(root, *names):
    return {path: (FileVersion.at_path(path), path.read_bytes())
            for name in names for path in (covariance_path(root, name), transforms_path(root, name))}


def _expected_uncertainty(root, name=ACTIVE_SOLUTION):
    snapshot = pose_files.read_pose_snapshot(root, name)
    micrometres = pose_files.centre_sigmas(snapshot)["b"] * 1000
    return f"{micrometres:.0f}&nbsp;µm", snapshot.registration["adjustment_id"]


def _assert_uncertainty_unavailable(text):
    assert "Centre uncertainty unavailable" in text
    assert "largest uncertainty" not in text


def _precheck(window, qtbot):
    button = window.register_panes.summary.buttons["Pre-check"]
    assert button.isVisible() and button.isEnabled()
    button.click()
    wait_for_result(qtbot, lambda: not window.job_queue.active and not window.project_state.view.network_check.checking)


def test_pending_solution_has_its_own_display_state(qtbot):
    window = RegisterHost()
    qtbot.addWidget(window)
    pending = {"adjustment_id": "unsaved"}
    window.project_state.update(pending=SimpleNamespace(document=pending), solution="saved")
    shown = window.files.read_displayed_solution()
    assert shown.document is pending and shown.label == "adjusted, not saved"
    assert shown.centre_problem is None
    assert window.project_state.view.solution == "saved"


def test_precheck_retries_a_transient_active_covariance_read(tmp_path, qtbot, covariance_reads):
    params = basic_project(tmp_path)
    assert adjust_project(tmp_path, params).adjustment.converged
    covariance = covariance_path(tmp_path)
    expected, adjustment = _expected_uncertainty(tmp_path)
    original = _record_versions(tmp_path, ACTIVE_SOLUTION)
    reads, failures = covariance_reads
    reads.clear()
    failures[covariance] = 1

    with open_window(qtbot, tmp_path) as window:
        summary = window.register_panes.summary
        fit = summary.cards["overall_fit"]
        _assert_uncertainty_unavailable(fit.text())
        assert reads == {covariance: 1}
        assert not window.project_state.view.read_problems[covariance.name].blocks_adjust

        summary.fill()
        window.files.refresh_from_disk(precheck=False)
        _assert_uncertainty_unavailable(fit.text())
        assert reads == {covariance: 1}

        previous = window.register_panes.precheck.result
        _precheck(window, qtbot)
        assert window.register_panes.precheck.result is not previous
        assert window.register_panes.precheck.result.ok
        assert reads == {covariance: 2}
        assert expected in fit.text() and "Centre uncertainty unavailable" not in fit.text()
        assert covariance.name not in window.project_state.view.read_problems
        assert window.project_state.view.adjustment_id == adjustment

        _precheck(window, qtbot)
        summary.fill()
        assert reads == {covariance: 2}
        assert expected in fit.text()
        assert _record_versions(tmp_path, ACTIVE_SOLUTION) == original


def test_precheck_refreshes_the_selected_uncertainty_when_active_pose_fails(
        tmp_path, qtbot, monkeypatch, covariance_reads):
    params = basic_project(tmp_path)
    assert adjust_project(tmp_path, params).adjustment.converged
    saved = keep_in_use(tmp_path).id
    markers = load_markers(tmp_path)
    save_markers(tmp_path, replace(markers, sigma_mm=4 * markers.sigma_mm))
    assert adjust_project(tmp_path, params).adjustment.converged
    active, selected = covariance_path(tmp_path), covariance_path(tmp_path, saved)
    active_sigma, active_id = _expected_uncertainty(tmp_path)
    selected_sigma, selected_id = _expected_uncertainty(tmp_path, saved)
    assert active_sigma != selected_sigma and active_id != selected_id
    original = _record_versions(tmp_path, ACTIVE_SOLUTION, saved)
    reads, failures = covariance_reads
    reads.clear()
    failures[selected] = 3

    with open_window(qtbot, tmp_path) as window:
        panes = window.register_panes
        fit = panes.summary.cards["overall_fit"]
        assert active_sigma in fit.text()
        tab = panes.solutions_tab
        panes.tabs.setCurrentWidget(tab.page)

        def select(name):
            index = tab.solution_index(name)
            assert index.isValid()
            tab.tree.setCurrentIndex(index)
            assert window.project_state.view.solution == (name or None)

        select(saved)
        _assert_uncertainty_unavailable(fit.text())
        shown = window.files.read_displayed_solution()
        assert shown.document["adjustment_id"] == selected_id and shown.centre_problem is not None
        assert shown.document["scans"]["b"].get("translation_std_max_mm") is None
        assert reads == {active: 1, selected: 1}
        panes.summary.fill()
        tab.refresh()
        assert reads == {active: 1, selected: 1}

        select(ACTIVE_SOLUTION)
        assert active_sigma in fit.text() and selected_sigma not in fit.text()
        select(saved)
        _assert_uncertainty_unavailable(fit.text())
        assert reads == {active: 1, selected: 2}

        def fail_active_pose(*_args, **_kwargs):
            raise OSError("Could not read the active pose")

        monkeypatch.setattr(registration_read, "load_registration", fail_active_pose)
        _precheck(window, qtbot)
        _assert_uncertainty_unavailable(fit.text())
        assert reads == {active: 1, selected: 3}
        assert window.project_state.view.read_problems["transforms.json"].blocks_adjust
        panes.summary.fill()
        assert reads == {active: 1, selected: 3}

        _precheck(window, qtbot)
        assert selected_sigma in fit.text() and active_sigma not in fit.text()
        assert "Centre uncertainty unavailable" not in fit.text()
        assert reads == {active: 1, selected: 4}
        view = window.project_state.view
        assert view.solution == saved and view.adjustment_id == active_id
        assert view.read_problems["transforms.json"].blocks_adjust

        _precheck(window, qtbot)
        assert reads == {active: 1, selected: 4}
        select(ACTIVE_SOLUTION)
        assert active_sigma in fit.text() and selected_sigma not in fit.text()
        select(saved)
        assert selected_sigma in fit.text()
        assert reads == {active: 1, selected: 4}
        assert _record_versions(tmp_path, ACTIVE_SOLUTION, saved) == original

        selected.write_bytes(b"An unreadable replacement covariance")
        changed = _record_versions(tmp_path, ACTIVE_SOLUTION, saved)
        assert changed[selected][0] != original[selected][0]
        assert all(version == original[path] for path, version in changed.items() if path != selected)
        assert selected_sigma in fit.text()

        _precheck(window, qtbot)
        _assert_uncertainty_unavailable(fit.text())
        assert reads == {active: 1, selected: 5}
        assert window.project_state.view.read_problems["transforms.json"].blocks_adjust
        assert window.project_state.view.solution == saved
        assert _record_versions(tmp_path, ACTIVE_SOLUTION, saved) == changed

        transforms_path(tmp_path, saved).write_bytes(b"An unreadable selected pose")
        shown = window.files.read_displayed_solution()
        assert window.project_state.view.solution is None
        assert shown.document["adjustment_id"] == active_id and shown.centre_problem is None
        assert "cannot be shown" in window.status_message(workspace="register")
