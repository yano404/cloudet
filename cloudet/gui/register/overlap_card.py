"""Show ICP diagnostics and the faces of the selected overlap."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtGui import QColor

from cloudet.gui.project_selection import OverlapKey
from cloudet.gui.common.jobs import JobName, JobOptions
from cloudet.core.se3 import transform_point, transform_rows
from cloudet.core.text import counted
from cloudet.gui.common.scene_content import CameraFit, CloudMark, LabelledPoint, PickTarget, SceneContent
from cloudet.register.overlap_cache import OVERLAP_POINTS_CHANGED
from cloudet.register.overlap_faces import LABELS, face_hint, named_faces
from cloudet.register import overlap_residuals, overlap_review

from .overlap_colours import UNFACED, face_colour
from cloudet.gui.common.status_marks import test_colour

GHOST_SCAN_OPACITY = 0.15  # Keep the registered scans behind the ICP points.
FACE_POINT_SIZE = 4  # Diameter in pixels of unselected face points.
HIGHLIGHT_POINT_SIZE = 7  # Diameter in pixels of selected face points.
FAINT_POINT_SIZE = 2  # Diameter in pixels when a point's face is not selected.
FAINT_COLOUR_FRACTION = 0.25  # Retain this fraction of the original colour.


def _dimmed(colour):
    source = QColor(colour)
    rgb = [int(component * FAINT_COLOUR_FRACTION + 255 * (1 - FAINT_COLOUR_FRACTION))
           for component in (source.red(), source.green(), source.blue())]
    return QColor(*rgb).name()


class OverlapCard:
    """Present overlap diagnostics and request its face measurements."""

    def __init__(self, window, positions):
        self.window = window
        self.positions = positions
        self.look_result = None
        self.look_spec = None
        self.look_labels = np.zeros(0, dtype=int)
        self._clouds = {}
        self.face_residuals = {}
        self.d2 = {}
        self._review_pair = None
        self._summary = []
        self._details = []
        self._included = None
        self._tip = ""
        self._face_share = 0.0

    def show_row(self, row):
        """Show the ICP summary before its points and faces become available."""
        self._summary, self._tip = self._diagnostics(row)
        self._included = None if row.by_rule else (
            not row.excluded, lambda on: self.positions.include(row.pair) if on else self.positions.exclude(row.pair))
        self.window.register_panes.set_card("<br>".join(self._summary), [], check=self._included, tip=self._tip)
        self.window.placed_view.show_focus(SceneContent(scans=(row.source, row.target), scan_opacity=GHOST_SCAN_OPACITY,
                                                label=f"overlap {row.label()}"))
        if row.status == "ok":
            self.look(row.pair)

    def _diagnostics(self, row):
        _, solution = self.window.files.shown_doc()
        state = ("used in Adjust" if not (row.excluded or row.by_rule or row.setting_off) else
                 "left out" if row.excluded else "left out by the rule" if row.by_rule else "not used (setting)")
        if row.differs:
            state += " · the solution " + ("used it" if row.in_use else "left it out")
        chi = row.test_chi2 / row.test_dof if row.test_p is not None and row.test_dof else None
        level = (self.window.project_state.view.settings.rules.test_level(row.test_p)
                 if row.test_p is not None and not row.approximate_check else None)
        mark = f"<span style='color:{test_colour(level).name()}'>● {level}</span>" if level else "—"
        if row.approximate_check:
            mark = "approximate · fixed weights"
        test = (f"χ²/dof {chi:.2f}, p {row.test_p:.2g}" if chi is not None else
                f"p {row.test_p:.2g}" if row.test_p is not None else "")
        parts = [f"<b>OVERLAP {row.label()}</b> · {state}",
                 (f"ICP: {row.inliers:,} matching points · RMS {row.rms_um:.0f} µm"
                  if row.inliers is not None and row.rms_um is not None else f"ICP: {row.status} {row.why}"),
                 f"test: {mark}" + (f" · {test}" if test else "")]
        return parts, self._diagnostics_tip(row, solution)

    def _diagnostics_tip(self, row, solution):
        precheck = self.window.register_panes.precheck.result
        held = next((item for item in precheck.overlaps if {item.source, item.target} == {row.source, row.target}),
                    None) if precheck is not None and precheck.ok else None
        weakest = ""
        if held is not None:
            sigma = held.weakest[1]
            weakest = ("weakest direction: not held (Pre-check)" if sigma == float("inf") else
                       f"weakest direction: 1σ {sigma:.0f} µm (Pre-check)")
        return "\n".join(filter(None, (
            f"{row.source} → {row.target}",
            f"ICP: point-to-plane, Tukey 0.2 mm, {self.window.project_state.view.settings.registration.voxel_mm:g} mm voxels, "
            f"{row.blocks if row.blocks is not None else '—'} blocks of 100 mm",
            weakest,
            f"residuals in the solution's fit: χ²/dof {row.chi2_dof:.2f}" if row.chi2_dof is not None else "",
            f"Adjust now: {row.adjust_now()}",
            (f"the {solution} " + ("used it" if row.in_use else "left it out"
                                  + (f" ({row.in_use_reason})" if row.in_use_reason else ""))) if row.differs else "",
            f"holds (Pre-check): {held.text()}" if held is not None else "",
        )))

    def same_look(self, look):
        """Check whether the displayed faces came from the same analysis and placement."""
        current = self.look_result
        return (current is not None and look is not None
                and (current.source, current.target) == (look.source, look.target)
                and current.found.version is look.found.version
                and np.array_equal(current.icp, look.icp))

    def is_current(self, look):
        """Check whether this analysis still belongs to the selected row and tab."""
        return (look is not None and self.positions.current_pair() == (look.source, look.target)
                and self.same_look(look) and self.window.register_panes.tabs.currentWidget() is self.positions.page)

    def look(self, pair):
        """Find the ICP points and their faces on a worker thread."""
        record = None if self.positions.edges is None else self.positions.edges.records.get(pair)
        if record is None or record.result is None:
            return
        root, params, scans = Path(self.window.project_state.view.root), self.window.project_state.view.settings.registration, self.window.project_state.view.scans
        panes = self.window.register_panes
        if panes.present_waiting_result(JobName.OVERLAP_FACES):
            return
        queue = self.window.job_queue
        cache = panes.overlap_faces
        geometry = overlap_review.OverlapGeometry.from_overlap(record)
        key = overlap_review.face_key(root, scans, geometry, params)
        request = self.window.project_state.request(JobName.OVERLAP_FACES, pair, key)

        def current():
            view = self.window.project_state.view
            if view.root != root:
                return False
            edge = None if self.positions.edges is None else self.positions.edges.records.get(pair)
            return (self.positions.current_pair() == pair and self.window.register_panes.tabs.currentWidget() is self.positions.page
                    and edge is not None and edge.result is not None
                    and overlap_review.face_key(root, view.scans, overlap_review.OverlapGeometry.from_overlap(edge),
                                                view.settings.registration) == key)

        self.window.status_now(f"Finding the points the ICP of {pair[0]} → {pair[1]} used …", workspace="register")

        def done(look):
            panes.present_result(JobName.OVERLAP_FACES, lambda _: self.show_look(look),
                                 current=lambda: current() and queue.accepts(request))

        queue.submit(JobName.OVERLAP_FACES, lambda _: overlap_review.look_at_overlap(root, params, scans, record, cache),
                     done, options=JobOptions(inputs=request, current=current))

    def show_look(self, look):
        """Show the ICP faces, then fill their table as measurements arrive."""
        if self._review_pair != (look.source, look.target):
            self._review_pair = None
        self.window.register_panes.discard_presentation(JobName.OVERLAP_RESIDUALS)
        same_analysis = self.same_look(look)
        if not same_analysis:
            self._clouds = {}
        self.look_result = look
        self.d2 = {}
        found = look.found
        if not look.has_thinned_clouds:
            self.look_spec = None
            self.look_labels = np.zeros(0, dtype=int)
            message = "Compute overlaps to show the points used by ICP." if look.needs_compute else look.why
            self.window.register_panes.set_card("<br>".join([*self._summary, message]), [], check=self._included,
                                            tip=f"{self._tip}\n{look.why}")
            self.window.status(message, workspace="register")
            return
        faces = named_faces(found)
        indices = {found.faces.index(face): index for index, face in enumerate(faces)}
        self.look_labels = np.array([indices.get(int(index), -1) for index in found.labels], dtype=int)
        self.look_spec = self._scene(look, faces)
        self.window.placed_view.show_focus(self.look_spec)
        self._show_point_counts(found)
        self._fill_card()
        state = self.window.project_state
        selection = state.selection.first(OverlapKey)
        if selection is not None and selection.matches((look.source, look.target)) and selection.face is not None:
            if same_analysis:
                self.highlight(selection.face)
            else:
                # A new analysis can assign the same row number to a different face.
                state.select_overlap_face(selection.pair, None, selection.placement)
                self.window.register_panes.card_table.clearSelection()
        self.window.status(f"Overlap {look.source} ↔ {look.target}: {counted(len(faces), 'face')} shown.",
                           workspace="register")
        self._next_difference(look, 0)

    def _scene(self, look, faces):
        clouds, labels, targets = [], [], []
        transform = self.window.project_state.view.transforms.get(look.target)
        found = look.found
        if transform is not None and len(found.points):
            points = transform_rows(transform, found.points)
            grey = self.look_labels < 0
            if grey.any():
                clouds.append(CloudMark("unfaced", points[grey], UNFACED, FAINT_POINT_SIZE))
            for index, face in enumerate(faces):
                xyz = points[self.look_labels == index]
                colour = face_colour(index)
                clouds.append(CloudMark(index, xyz, colour, FACE_POINT_SIZE, front=True))
                targets.append(PickTarget(index, xyz))
                position = transform_point(transform, np.asarray(face.anchor if face.anchor is not None else face.centroid))
                text = f"face {LABELS[index]} · {face.n_points / max(found.n_overlap, 1):.0%}"
                labels.append(LabelledPoint(index, position, colour, text, symbol="circle", front=True))
        row = self.positions.row((look.source, look.target))
        return SceneContent(scans=(look.source, look.target), points=tuple(labels), clouds=tuple(clouds),
                            targets=tuple(targets), on_pick=self.picked_in_3d, scan_opacity=GHOST_SCAN_OPACITY,
                            fit=CameraFit.MARKS if labels else CameraFit.SCANS,
                            label=f"overlap {row.label() if row else ''} · the ICP's points by face (grey: no face)")

    def _show_point_counts(self, found):
        self._details = self._summary.copy()
        count, total = found.n_overlap, found.n_correspondences
        if len(self._details) > 1:
            self._details[1] = (f"ICP: {count:,} of {total:,} pairs ({count / max(total, 1):.0%})"
                                + (f" · RMS {found.rms_um:.0f} µm" if found.rms_um is not None else ""))
        self._face_share = int((self.look_labels >= 0).sum()) / max(count, 1)

    def review_largest(self, pair):
        """Request the largest local face difference after this overlap is measured."""
        self._review_pair = pair

    def _open_requested_face(self, look):
        if self._review_pair != (look.source, look.target):
            return
        self._review_pair = None
        differences = [(abs(values[0]), index) for index, values in self.d2.items() if values[0] is not None]
        if differences:
            self.positions.review_face(max(differences)[1], "joint")

    def _next_difference(self, look, index):
        if not self.is_current(look):
            return
        if index >= len(named_faces(look.found)):
            self._open_requested_face(look)
            if index:
                self.window.status(f"Overlap {look.source} ↔ {look.target}: {counted(index, 'face')}.",
                                   workspace="register")
            return
        state = self.window.project_state
        view = state.view
        root = Path(view.root)
        transforms = dict(view.transforms)
        voxel = float(view.settings.registration.voxel_mm)
        cache, clouds = self.face_residuals, self._clouds
        queue = self.window.job_queue
        panes = self.window.register_panes
        versions = (view.adjustment_id, voxel, look.source_version)
        inputs = state.request(JobName.OVERLAP_RESIDUALS, (look.source, look.target, index), versions)
        if index == 0:
            self.window.status_now("Measuring the faces over the ICP points …", workspace="register")

        def version_now():
            current_view = state.view
            cloud_version = overlap_residuals.residual_source_version(root, current_view.scans, look, voxel)
            return current_view.adjustment_id, current_view.settings.registration.voxel_mm, cloud_version

        def outdated():
            if current():
                self.window.status(OVERLAP_POINTS_CHANGED, workspace="register")

        def present(differences):
            self.d2.update(differences)
            self._fill_card()
            self._next_difference(look, index + 1)

        def current():
            return (self.is_current(look) and view.adjustment_id == state.view.adjustment_id
                    and voxel == state.view.settings.registration.voxel_mm)

        def done(differences):
            panes.present_result(JobName.OVERLAP_RESIDUALS, lambda _: present(differences),
                                 current=lambda: current() and queue.accepts(inputs, version_now))

        queue.submit(JobName.OVERLAP_RESIDUALS,
                     lambda job: overlap_residuals.faces_d(root, look, transforms, voxel, cache, clouds,
                                                                 job.cancelled, only={index}),
                     done, options=JobOptions(inputs=inputs, versions=version_now, current=current,
                                              on_outdated=outdated))

    def _difference_text(self, index, placement):
        if index not in self.d2:
            return "…"
        value = self.d2[index][placement]
        return "—" if value is None else f"{value:+.0f} µm"

    def _fill_card(self):
        look = self.look_result
        found = look.found
        transform = self.window.project_state.view.transforms.get(look.target)
        rows = [(f"face {LABELS[index]}", face_hint(face, transform), f"{face.n_points / max(found.n_overlap, 1):.0%}",
                 self._difference_text(index, 0), self._difference_text(index, 1))
                for index, face in enumerate(named_faces(found))]
        head = (f"<span style='color:#666'>faces · {self._face_share:.0%} of the ICP's points · "
                "d over the ICP's points (2 mm)</span>")
        tip = (self._tip + "\nfaces: ≥ 2 % of the ICP's points (the rest grey: edges, steps, small "
               "cells); d: the source's side, over the cells where the ICP has points (the Review: over the whole face)"
               + (f"\n{look.why}" if look.why else ""))
        self.window.register_panes.set_card("<br>".join([*self._details, head]), [], tip=tip, check=self._included,
                          table=(("face", "kind and direction", "of the ICP's points", "d · Solution", "d · ICP only"),
                                 rows, lambda index: self.positions.review_face(index, "joint"),
                                 [face_colour(index) for index in range(len(rows))]))
        selection = self.window.project_state.selection.first(OverlapKey)
        if selection is not None and selection.matches((look.source, look.target)) and selection.face is not None:
            table = self.window.register_panes.card_table
            table.selectRow(selection.face)

    def highlight(self, index):
        """Emphasize the chosen face and keep the camera."""
        scene = self.look_spec
        if scene is not None and 0 <= index < len(scene.targets):
            table = self.window.register_panes.card_table
            table.selectRow(index)
            clouds = tuple(replace(cloud, size=HIGHLIGHT_POINT_SIZE) if cloud.key == index
                           else replace(cloud, colour=_dimmed(cloud.colour), size=FAINT_POINT_SIZE)
                           for cloud in scene.clouds)
            label = scene.label + f" · face {LABELS[index]} chosen (the others faint)"
            self.window.placed_view.restyle(replace(scene, clouds=clouds, fit=CameraFit.KEEP, label=label))

    def picked_in_3d(self, index, _modifiers=None):
        """Open Review for a face selected in the 3D view."""
        self.positions.review_face(index, "joint")
