"""Show placed Measure scans and dispatch actions on their marks."""

from dataclasses import replace

from PySide6.QtCore import Qt

from cloudet.core.se3 import make_transform
from cloudet.data.pose_files import lone_scan
from cloudet.gui.common.face_regions import SELECTED_OUTLINE_WIDTH
from cloudet.gui.common.scene_content import CameraFit, REGISTERED_CAPTION_PREFIX, SceneContent
from cloudet.gui.common.selection import selected_marks
from cloudet.gui.measure.face_marks import face_marks
from cloudet.gui.measure.scene import SceneItemKind, compose_scene, review_marks
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.measure.view_coordinates import ViewCoordinates
from cloudet.gui.project_selection import PlaneKey


class MeasureViewport:
    """Own the placed scene and the coordinates it displays."""

    def __init__(self, page, placed):
        self.page = page
        self.window = page.window
        self.placed = placed
        self.coordinates = ViewCoordinates(self.window.view3d, self._redraw_coordinates)
        self.scan_scene = None

    @property
    def photos(self):
        """Return the photo points selected in either workspace."""
        return self.window.project_state.selection.photo_names

    def selected_visible_photos(self):
        """Return the selected photo points that can be acted on in the scene."""
        selection = self.photos
        content = self.placed.content
        targets = content.targets if content is not None else ()
        return {target.key.identity for target in targets
                if target.key.kind is SceneItemKind.PHOTO and target.key.identity in selection}

    def refresh_scene(self):
        """Refresh the marks without replacing the displayed scan geometry."""
        self._restyle_scene(self._review_marks())

    def refresh_review_marks(self):
        """Draw the support for the current Review selection in both views."""
        review = self._review_marks()
        self.page.faces.residuals.highlight_points(review.section, review.photo_marks)
        self._restyle_scene(review)

    def _review_marks(self):
        source, point = self.page.faces.review.highlighted()
        target = self.page.faces.map_target
        current = target is not None and target.face == self.page.selected_face and target.record == self.page.faces.record
        return review_marks(self.page.faces.map if current else None, source, point, self.coordinates.points, self.placed.colour)

    def _restyle_scene(self, review):
        if self.window.workspace == "measure" and self.scan_scene is not None:
            base = replace(self.scan_scene, fit=CameraFit.KEEP)
            self.placed.restyle(self._compose_scene(base, review))

    def show_scans(self, view):
        """Show the scans and marks in the current display coordinates."""
        poses = self.survey_poses()
        fixed = not view.transforms and bool(poses)
        placed = tuple(scan for scan in view.scans if scan.id in poses)
        visible = tuple(scan.id for scan in placed if self.window.position_visibility.includes(scan.position_key))
        label = "scans shown: all" if visible and len(placed) == len(visible) else f"scans shown: {len(visible)}"
        fit = CameraFit.SCENE if self.placed.content is None else CameraFit.KEEP
        prefix = "scan's own axes · " if fixed else REGISTERED_CAPTION_PREFIX
        transforms = poses if self.page.timeline.preview is not None else None
        if self.coordinates.frame is not None:
            prefix = "display axes · "
            transforms = self.coordinates.frame.place_transforms(poses)
        self.scan_scene = SceneContent(scans=visible, label=label, scan_opacity=1.0, fit=fit,
                                       own_axes=fixed and transforms is None, transforms=transforms, caption_prefix=prefix)
        self.placed.show_focus(self._compose_scene(self.scan_scene, self._review_marks()))

    def _compose_scene(self, base, review):
        historical = self.page.timeline.preview is not None
        catalogue = face_marks(self.page.objects, self.page.faces.record, self.page.face_search, base.scans, self.page.selected_face,
                               self.coordinates.points, only=self.page.edits.only_face, historical=historical,
                               selected_photos=self.photos if self.page.stage is not MeasureStage.BUILD and not historical else None)
        inspection = self.page.inspection.scene(self.coordinates.points, base.scans)
        assembly = self.page.assembly.results.scene(self.coordinates.points)
        draft = self.page.assembly.draft
        can_pick_faces = draft is None or "plane" in draft.possible_kinds()
        if draft is not None:
            faces = self.page.faces.record.body["faces"] if self.page.faces.record is not None else {}
            catalogue = replace(catalogue, targets=tuple(
                replace(mark, highlight_on_hover=True) for mark in catalogue.targets
                if mark.key.kind is SceneItemKind.FACE and faces.get(mark.key.identity, {}).get("plane") is not None
            ))
            assembly.targets = [replace(mark, highlight_on_hover=True) for mark in assembly.targets]
            operand = draft.selected_operand
            if draft.edit is not None and operand is not None and operand.face_id is not None:
                colour = self.window.view3d.palette().highlight().color().name()
                catalogue = replace(catalogue, strokes=tuple(
                    replace(stroke, colour=colour, width=SELECTED_OUTLINE_WIDTH)
                    if stroke.key is not None and stroke.key[0] == operand.face_id else stroke
                    for stroke in catalogue.strokes
                ))
        return compose_scene(base, catalogue, review, inspection, assembly, can_pick_faces=can_pick_faces,
                             on_pick=self.choose_scene_item, on_context=None if historical else self.page.edits.scene_menu,
                             on_region=self.choose_photo_region if self.page.stage is not MeasureStage.BUILD else None,
                             on_escape=self.escape)

    def choose_scene_item(self, item, modifiers=Qt.NoModifier):
        """Dispatch a click to the action named by the clicked mark."""
        identity = item.identity
        if item.kind is SceneItemKind.FACE:
            current = self.page.selected_face
            self.page.browser.choose_face(identity)
            if current == identity:
                self.page.assembly.choose_face(identity)
        elif item.kind is SceneItemKind.PHOTO:
            face = self.page.objects.face_of_photo(identity)
            selected = selected_marks(self.photos, (identity,), modifiers)
            self.window.project_state.select_photo_points(selected, primary=identity)
            if not modifiers & Qt.ShiftModifier:
                self.page.browser.choose_face(face.id)
            self.refresh_scene()
        elif item.kind is SceneItemKind.QUANTITY:
            self.page.assembly.choose_quantity(identity)
        elif item.kind is SceneItemKind.EXPORT_MARK:
            self.page.assembly.results.toggle_export(identity)
        elif item.kind is SceneItemKind.INSPECTION_PART:
            self.page.inspection.choose_part(identity)
        elif item.kind is SceneItemKind.MARK_PLANE:
            self.page.selection_view.choose_mark_guide(PlaneKey(identity, item.plane_id))

    def choose_photo_region(self, items, modifiers):
        """Add or replace the selection with the photo points inside the rectangle."""
        selected = selected_marks(self.photos, (item.identity for item in items), modifiers, rectangle=True)
        self.window.project_state.select_photo_points(selected)
        self.refresh_scene()

    def escape(self):
        """Cancel a pending operation before clearing the selected geometry."""
        if self.page.assembly.draft is not None:
            self.page.assembly.cancel()
            return
        if self.page.mark_guide is not None:
            self.page.selection_view.choose_mark_guide(None)
            return
        self.window.project_state.select_photo_points(())
        self.page.browser.clear_catalogue_choice()
        self.refresh_scene()

    def survey_poses(self):
        """Return placements used by measurement, including a lone unadjusted scan."""
        view = self.window.project_state.view
        if self.page.timeline.preview is not None:
            return self.page.timeline.preview.transforms
        if view.transforms:
            return view.transforms
        fixed = lone_scan(view.root, view.scans)
        return {fixed: make_transform()} if fixed else {}

    def focus(self, point):
        """Focus on a point specified in the measured survey coordinates."""
        self.window.view3d.focus_at(self.coordinates.points(point))

    def show_display_axes(self, enabled):
        """Use aligned coordinates when the displayed assembly has a frame."""
        saved = self.page.faces.record
        frame = saved.body["assembly"].get("frame") if enabled and saved is not None else None
        self.coordinates.use(frame)

    def _redraw_coordinates(self):
        self.show_scans(self.window.project_state.view)
        self.refresh_review_marks()

    def survey_ray(self):
        """Return the shared pointer ray expressed in the saved survey frame."""
        return self.coordinates.survey_ray()
