"""The overview shares the existing markers and keeps position preferences."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QStyle, QStyleOptionViewItem

from cloudet.gui.project_selection import MarkerKey, ReferenceConeKey
from cloudet.core.plyio import write_ply_xyz
from cloudet.data import scan_projects
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.data.settings import RegistrationParams
from cloudet.gui.common import placed_scans
from cloudet.gui.register.observation_rows import load_observation_rows
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.register.position_edits import move_cone_file
from tests.support.register_testbed import open_window, root


pytestmark = pytest.mark.rendering


@pytest.fixture
def overview_root(root):
    scans = load_scans(root)
    scans = ScanSet([*scans, Scan("a_second", "a.ply", position_id="datum"),
                     Scan("unassigned", "b.ply")], scans.positions)
    save_scans(root, scans)
    solution = load_registration(root)
    solution["transforms"]["a_second"] = solution["transforms"]["a"]
    solution["transforms"]["unassigned"] = solution["transforms"]["b"]
    store_payload(transforms_path(root), TRANSFORMS, solution, root=root)
    markers = load_markers(root)
    stickers = [
        Observation(scan, name, (110.0, 120.0, 30.2), kind="sticker", face_xyz=(110.0, 120.0, 30.0),
                    normal=(0.0, 0.0, 1.0), offset_mm=0.2)
        for scan, name in (("a", "S001"), ("b", "S002"), ("unassigned", "S003"))
    ]
    distant = Observation("unassigned", "T far", (830., 240., 180.))
    save_markers(root, MarkerSet([*markers, *stickers, distant], sigma_mm=markers.sigma_mm))
    save_matches(root, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "S001")], 2.0))
    return root


def select_overview(window, qtbot):
    """Choose All positions from the tree and wait for its clouds."""
    positions = window.register_panes.scans_tab
    window.register_panes.tabs.setCurrentWidget(positions.page)
    row = positions.tree.model().index(0, 0)
    assert row.data() == "All positions"
    positions.tree.setCurrentIndex(row)
    qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)
    return positions


@pytest.fixture
def overview(qtbot, overview_root):
    with open_window(qtbot, overview_root) as window:
        select_overview(window, qtbot)
        yield window


def test_shows_placed_scans_with_markers(overview):
    """Shows the registered scans with their markers."""
    scene = overview.placed_view.content
    assert set(overview.placed_view.scans_shown) == {"a", "a_second", "b", "unassigned"}
    glyphs = {(mark.label, mark.symbol) for mark in scene.points}
    assert glyphs >= {("T1", "cross"), ("S001 · P1", "filled_circle"), ("S002", "circle"), ("S003", "circle")}
    assert sum(mark.symbol == "cross" for mark in scene.points) == 9
    assert overview.register_panes.table.position_filter is None


def test_overview_clouds_are_opaque(overview):
    for scan in overview.placed_view.scans_shown:
        actor, = overview.view3d.scene.actors_for("scan", scan)
        assert actor.GetProperty().GetOpacity() == 1.0


def test_local_limit_reloads_display(overview_root, qtbot):
    """Reloads display points when the local limit changes."""
    limit = 10_000
    indices = np.arange(limit + 500)
    write_ply_xyz(overview_root / "a.ply", np.column_stack((indices % 110, indices // 110, np.zeros_like(indices))))
    with open_window(qtbot, overview_root) as window:
        select_overview(window, qtbot)
        assert len(window.placed_view.points["a"]) > limit

        window.preferences.update(overlay_max_points=limit)
        qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)

        actor, = window.view3d.scene.actors_for("scan", "a")
        assert actor.GetMapper().GetInput().GetNumberOfPoints() == limit


def test_position_colour_covers_members(overview):
    """Uses the position colour for each member."""
    positions = overview.register_panes.scans_tab
    positions.tree.setCurrentIndex(positions.nodes["position", "datum"])

    content = overview.placed_view.content
    assert set(content.scans) == {"a", "a_second"}
    assert content.uniform_scan_colour == overview.placed_view.colour("a")


def test_overview_uses_scan_colours(overview):
    """The overview colours each scan separately."""
    scene = overview.view3d.scene
    positions = overview.register_panes.scans_tab

    for scan in overview.placed_view.scans_shown:
        actor, = scene.actors_for("scan", scan)
        colour = QColor.fromRgbF(*actor.GetProperty().GetColor())
        icon = positions.nodes["scan", scan].data(Qt.DecorationRole).pixmap(16).toImage()
        assert colour.name() == icon.pixelColor(icon.rect().center()).name()


def test_the_caption_has_no_scan_legend(overview):
    assert overview.view3d.caption.text() == "registered · All positions · cones × · stickers ● paired, ○ unpaired"


def in_camera(view, point):
    """Check whether a world point appears inside the rendered image."""
    renderer = view.plotter.renderer
    projection = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
        renderer.GetTiledAspectRatio(), -1, 1,
    )
    x, y, z, w = projection.MultiplyPoint((*point, 1.))
    return max(abs(x), abs(y), abs(z)) < w


def test_fit_includes_outlying_marker(overview):
    """Fit includes a marker outside the scans."""
    view = overview.view3d
    marker = next(mark for mark in overview.placed_view.content.points if mark.label == "T far")
    assert in_camera(view, marker.position)


def click_visibility(qtbot, positions, position_id):
    """Click the native indicator without choosing the row's label."""
    tree = positions.tree
    row = positions.nodes["position", position_id]
    tree.scrollTo(row)
    bounds = tree.visualRect(row)
    option = QStyleOptionViewItem()
    option.widget = tree
    option.features = QStyleOptionViewItem.HasCheckIndicator
    option.rect = QRect(tree.columnViewportPosition(1), bounds.y(), tree.columnWidth(1), bounds.height())
    indicator = tree.style().subElementRect(QStyle.SE_ItemViewItemCheckIndicator, option, tree)
    qtbot.mouseClick(tree.viewport(), Qt.LeftButton, pos=indicator.center())


def test_unchecking_hides_position(overview, qtbot):
    """Unchecking removes the position geometry."""
    positions = overview.register_panes.scans_tab
    click_visibility(qtbot, positions, "side")

    assert positions.tree.currentIndex().data() == "All positions"
    assert set(overview.placed_view.scans_shown) == {"a", "a_second", "unassigned"}
    assert all(mark.key[1] != "side" for mark in overview.placed_view.content.points)


def test_reshow_reuses_scan_actor(overview, qtbot):
    """Reshowing a position reuses its scan actor."""
    positions = overview.register_panes.scans_tab
    scene = overview.view3d.scene
    actor, = scene.actors_for("scan", "a")

    click_visibility(qtbot, positions, "datum")
    assert not actor.GetVisibility()
    click_visibility(qtbot, positions, "datum")
    current, = scene.actors_for("scan", "a")

    assert current is actor
    assert current.GetVisibility()


def test_leaving_overview_releases_actors(overview, qtbot):
    """Leaving all positions releases hidden scan actors."""
    positions = overview.register_panes.scans_tab
    click_visibility(qtbot, positions, "datum")
    positions.tree.setCurrentIndex(positions.nodes["position", "side"])

    assert not overview.view3d.scene.actors_for("scan", "a")


def test_visibility_keeps_camera(overview):
    """Visibility keeps the camera position."""
    view = overview.view3d
    view.plotter.camera_position = [(315., 210., 160.), (55., 40., 70.), (0., 0., 1.)]
    camera = view.camera_state().position
    checkbox = overview.register_panes.scans_tab.nodes["position", "datum"].siblingAtColumn(1)
    checkbox.model().setData(checkbox, Qt.Unchecked, Qt.CheckStateRole)

    assert view.camera_state().position == camera


def test_reopen_keeps_unassigned_visibility(overview_root, qtbot):
    """Reopening restores unassigned visibility."""
    with open_window(qtbot, overview_root) as window:
        positions = select_overview(window, qtbot)
        checkbox = positions.nodes["position", ""].siblingAtColumn(1)
        checkbox.model().setData(checkbox, Qt.Unchecked, Qt.CheckStateRole)

    with open_window(qtbot, overview_root) as window:
        positions = select_overview(window, qtbot)
        assert positions.nodes["position", ""].siblingAtColumn(1).data(Qt.CheckStateRole) == Qt.Unchecked
        assert "unassigned" not in window.placed_view.scans_shown


def add_unassigned_cones(root, *, registered):
    """Add two probes with the same local coordinate at distinct scan poses."""
    catalog = load_scans(root)
    scans = ScanSet([*catalog, Scan("separate", "a.ply")], catalog.positions)
    save_scans(root, scans)
    markers = load_markers(root)
    probe = (30., 80., 60.)
    observations = [*markers, Observation("unassigned", "First probe", probe),
                    Observation("separate", "Second probe", probe)]
    save_markers(root, MarkerSet(observations, sigma_mm=markers.sigma_mm))
    solution = load_registration(root)
    solution["transforms"]["unassigned"] = np.eye(4).tolist()
    offset = np.array([120., 80., 30.])
    if registered:
        matrix = np.eye(4)
        matrix[:3, 3] = offset
        solution["transforms"]["separate"] = matrix.tolist()
    store_payload(transforms_path(root), TRANSFORMS, solution, root=root)
    return np.array(probe), offset


@pytest.mark.parametrize("overview_selected", [True, False], ids=["all", "unassigned"])
def test_unassigned_cone_follows_scan(overview_root, qtbot, overview_selected):
    """Unassigned cones follow their own scans."""
    probe, offset = add_unassigned_cones(overview_root, registered=True)
    with open_window(qtbot, overview_root) as window:
        positions = select_overview(window, qtbot)
        if not overview_selected:
            positions.tree.setCurrentIndex(positions.nodes["position", ""])
        marks = {mark.label: mark.position for mark in window.placed_view.content.points}
        np.testing.assert_allclose(marks["First probe"], probe)
        np.testing.assert_allclose(marks["Second probe"], probe + offset)


def test_reports_cone_without_pose(overview_root, qtbot):
    """Reports the cone without a saved pose."""
    add_unassigned_cones(overview_root, registered=False)
    with open_window(qtbot, overview_root) as window:
        select_overview(window, qtbot)
        labels = {mark.label for mark in window.placed_view.content.points}
        assert "Second probe" not in labels
        assert "1 without a saved pose" in window.status_message(workspace="register")


def test_initial_fit_tracks_visibility(overview_root, qtbot, monkeypatch):
    """Initial fit follows visibility changes during loading."""
    catalog = load_scans(overview_root)
    save_scans(overview_root, ScanSet([*catalog, Scan("distant", "a.ply")], catalog.positions))
    solution = load_registration(overview_root)
    far_pose = np.eye(4)
    far_pose[:3, 3] = (2400., 400., 0.)
    solution["transforms"]["distant"] = far_pose.tolist()
    store_payload(transforms_path(overview_root), TRANSFORMS, solution, root=overview_root)
    started, release = Event(), Event()
    read = placed_scans.read_display_clouds

    def delayed(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return read(*args, **kwargs)

    monkeypatch.setattr(placed_scans, "read_display_clouds", delayed)
    with open_window(qtbot, overview_root) as window:
        positions = window.register_panes.scans_tab
        window.register_panes.tabs.setCurrentWidget(positions.page)
        positions.tree.setCurrentIndex(positions.tree.model().index(0, 0))
        try:
            qtbot.waitUntil(started.is_set)
            checkbox = positions.nodes["position", "side"].siblingAtColumn(1)
            checkbox.model().setData(checkbox, Qt.Unchecked, Qt.CheckStateRole)
        finally:
            release.set()
        view = window.view3d
        qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)
        distant, = view.scene.actors_for("scan", "distant")
        assert in_camera(view, distant.GetMapper().GetInput().GetPoint(0))



def test_fit_keeps_markers_for_failed_cloud(overview_root, qtbot):
    """Initial fit includes markers from an unreadable scan."""
    catalog = load_scans(overview_root)
    scans = [replace(scan, cloud="missing.ply") if scan.id == "unassigned" else scan for scan in catalog]
    save_scans(overview_root, ScanSet(scans, catalog.positions))
    with open_window(qtbot, overview_root) as window:
        select_overview(window, qtbot)
        view = window.view3d
        marker = next(mark for mark in window.placed_view.content.points if mark.label == "T far")

        assert in_camera(view, marker.position)
        assert view.scene.actors_for("scan", "a")
        assert "Display points not read · unassigned:" in window.status_message(workspace="register")


@pytest.fixture
def imported_probe(overview_root):
    """Add an imported cone file to the side position."""
    filename = "markers_位置 2.txt"
    markers = load_markers(overview_root)
    imported = Observation("b", "Imported", (40., 70., 60.), source=f"{filename}:1 (P1-T20)",
                           position_id="side")
    entered = Observation("unassigned", "Entered", (40., 70., 60.), source="typed")
    save_markers(overview_root, replace(markers, observations=[*markers, imported, entered]))
    return overview_root, filename


@pytest.fixture
def moved_probe(imported_probe):
    """Move the cone file while its previous scan keeps a saved pose."""
    root, filename = imported_probe
    move_cone_file(root, "side", filename, "")
    return root


def test_menu_restores_cone_file(imported_probe, qtbot, monkeypatch):
    root, filename = imported_probe
    with open_window(qtbot, root) as window:
        positions = select_overview(window, qtbot)
        positions.tree.setCurrentIndex(positions.nodes["cone file", "side", filename])
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Accepted)
        positions.move_button.click()
        assert next(row for row in load_markers(root) if row.marker == "Imported").position_id == "datum"

        action = window.edit_history.action
        assert action.isEnabled() and action.text() == "Undo Move cone file"
        action.trigger()
        qtbot.waitUntil(lambda: not window.job_queue.sequence.busy)

        reading = next(row for row in load_markers(root) if row.marker == "Imported")
        assert reading.position_id == "side"


@pytest.mark.parametrize("tab", ["Positions", "Objects"])
def test_moved_probe_has_no_scene_mark(moved_probe, qtbot, tab):
    with open_window(qtbot, moved_probe) as window:
        if tab == "Positions":
            positions = select_overview(window, qtbot)
            positions.tree.setCurrentIndex(positions.nodes["position", ""])
        else:
            objects = window.register_panes.objects_tab
            window.register_panes.tabs.setCurrentWidget(objects.page)
            qtbot.waitUntil(lambda: objects.reads.worker is None)
            objects.tree.setCurrentIndex(objects.register_index(ReferenceConeKey("Imported", "b")))

        assert all(not point.label.startswith("Imported") for point in window.placed_view.content.points)


def test_entered_probe_uses_scan_pose(moved_probe, qtbot):
    """Entered probe uses its saved scan pose in objects."""
    with open_window(qtbot, moved_probe) as window:
        objects = window.register_panes.objects_tab
        window.register_panes.tabs.setCurrentWidget(objects.page)
        qtbot.waitUntil(lambda: objects.reads.worker is None)
        objects.tree.setCurrentIndex(objects.register_index(ReferenceConeKey("Entered", "unassigned")))

        mark, = window.placed_view.content.points
        np.testing.assert_array_equal(mark.position, [39.5, 70.3, 59.75])


def test_observations_keep_moved_probe_key(moved_probe):
    """Observations keep the moved probe edit key."""
    rows = load_observation_rows(moved_probe, RegistrationParams(), None)
    probe = next(row for row in rows if row.key == ("cone", "b", "Imported"))
    assert probe.status == "not in a position"
    assert probe.scans == "—"


def test_adjust_excludes_moved_probe(moved_probe):
    """Adjust inputs exclude the moved probe."""
    params = RegistrationParams(use_edges=False, use_photogrammetry=False)
    inputs = adjustment_inputs(moved_probe, params)
    assert {row.marker: row.scan for row in inputs.markers}.get("Imported") is None


def test_adjust_keeps_entered_probe_scan(moved_probe):
    """Adjust inputs keep the entered probe scan."""
    params = RegistrationParams(use_edges=False, use_photogrammetry=False)
    inputs = adjustment_inputs(moved_probe, params)
    assert {row.marker: row.scan for row in inputs.markers}["Entered"] == "unassigned"


def test_visibility_does_not_retry_cloud(overview_root, qtbot, monkeypatch):
    """Visibility changes do not read a failed cloud again."""
    catalog = load_scans(overview_root)
    scans = [replace(scan, cloud="missing.ply") if scan.id == "unassigned" else scan for scan in catalog]
    save_scans(overview_root, ScanSet(scans, catalog.positions))
    attempts = []
    read = scan_projects.scan_display_xyz

    def record_read(root, scan, **options):
        attempts.append(scan.id)
        return read(root, scan, **options)

    with open_window(qtbot, overview_root) as window:
        qtbot.waitUntil(lambda: window.placed_view.reads.wanted is None, timeout=10_000)
        monkeypatch.setattr(scan_projects, "scan_display_xyz", record_read)
        positions = select_overview(window, qtbot)
        checkbox = positions.nodes["position", "side"].siblingAtColumn(1)
        checkbox.model().setData(checkbox, Qt.Unchecked, Qt.CheckStateRole)
        qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)

        assert attempts.count("unassigned") == 1


def test_reports_why_moved_probe_is_omitted(moved_probe, qtbot):
    """The omission reason for a moved probe."""
    with open_window(qtbot, moved_probe) as window:
        positions = select_overview(window, qtbot)
        positions.tree.setCurrentIndex(positions.nodes["position", ""])
        qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)

        assert "1 not in a position" in window.status_message(workspace="register")



def test_visibility_keeps_failed_read_result(overview_root, qtbot, monkeypatch):
    """Visibility changed during read keeps failed scan results."""
    catalog = load_scans(overview_root)
    scans = [replace(scan, cloud="missing.ply") if scan.id == "unassigned" else scan for scan in catalog]
    save_scans(overview_root, ScanSet(scans, catalog.positions))
    started, release = Event(), Event()
    attempts = []
    read = scan_projects.scan_display_xyz

    def held_read(root, scan, **options):
        if scan.id == "unassigned":
            attempts.append(scan.id)
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not release the cloud read")
        return read(root, scan, **options)

    with open_window(qtbot, overview_root) as window:
        qtbot.waitUntil(lambda: window.placed_view.reads.wanted is None, timeout=10_000)
        monkeypatch.setattr(scan_projects, "scan_display_xyz", held_read)
        positions = window.register_panes.scans_tab
        window.register_panes.tabs.setCurrentWidget(positions.page)
        positions.tree.setCurrentIndex(positions.tree.model().index(0, 0))
        try:
            qtbot.waitUntil(started.is_set)
            checkbox = positions.nodes["position", "side"].siblingAtColumn(1)
            checkbox.model().setData(checkbox, Qt.Unchecked, Qt.CheckStateRole)
        finally:
            release.set()
        qtbot.waitUntil(lambda: window.placed_view.reads.worker is None)

        assert attempts == ["unassigned"]


def test_scan_rows_show_the_catalogue_colour(overview):
    positions = overview.register_panes.scans_tab
    row = positions.nodes["scan", "a_second"]
    icon = row.data(Qt.DecorationRole).pixmap(16).toImage()

    assert icon.pixelColor(icon.rect().center()).name() == overview.placed_view.colour("a_second")


def test_position_rows_have_no_scan_dot(overview):
    assert overview.register_panes.scans_tab.nodes["position", "datum"].data(Qt.DecorationRole) is None


@pytest.mark.parametrize(
    "node_key",
    [
        pytest.param(MarkerKey("S001", scan="a"), id="sticker"),
        pytest.param(ReferenceConeKey("T1", "a"), id="cone"),
    ],
)
def test_observation_rows_have_scan_dot(overview, node_key):
    objects = overview.register_panes.objects_tab

    assert not objects.register_index(node_key).data(Qt.DecorationRole) is None
