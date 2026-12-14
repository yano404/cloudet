"""Apply the Mark Browser's plane and sticker edits."""

from functools import partial
from time import perf_counter

from PySide6.QtWidgets import QDialog, QMessageBox

from cloudet.gui.common.edit_history import UndoRecord
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.gui.mark.edit_state import entity_signature
from cloudet.gui.mark.entity_labels import circle_label
from cloudet.gui.project_selection import CircleKey
from cloudet.mark.merge_fit import fit_merged_plane, merged_region


class PlaneTreeEdits:
    """Apply commands to the selected scan's editable records."""

    def __init__(self, page, selected_plane_ids, refresh_tree):
        self.page = page
        self.selected_plane_ids = selected_plane_ids
        self.refresh_tree = refresh_tree

    def merge_selected(self):
        """Fuse planes that cover one physical face into a single plane."""
        ids = self.selected_plane_ids()
        if len(ids) < 2:
            raise UserError(
                "Select two planes in 3D or in the tree. Hold Shift to add a plane in 3D."
            )
        planes = [self.page.edits.get_plane(plane_id) for plane_id in ids]
        if any(plane is None for plane in planes):
            raise UserError("The selected planes changed. Select them again.")
        self.page.merge_preview.refresh(ids)
        openings = self.page.merge_preview.result
        if openings is None:
            return
        warning = openings.above(self.page.state.settings.rules.mark_merge_opening_mm)
        reason = self.page.merge_preview.unchecked_reason()
        if reason is not None or warning is not None:
            measured = "" if warning is None else f"The measured opening reaches {warning.distance_mm:.3g} mm."
            summary = (f"The opening could not be checked: {reason}. Merge anyway?" if reason is not None else
                       f"These planes are up to {warning.distance_mm:.3g} mm apart where they have points "
                       f"(offset {warning.offset_mm:.3g} mm, tilt {warning.tilt_mrad:.3g} mrad). "
                       "Merge them into one plane?")
            dialog = LongMessage(self.page, "Merge planes", summary, measured if reason is not None else "", ok="Merge")
            if self.page.window().dialogs.run(dialog) != QDialog.Accepted:
                self.page.window().status("Merge cancelled.", workspace="mark")
                return
        self.page.run_mark_operation(self._merge_steps(ids))

    def _merge_steps(self, ids):
        page = self.page
        window = page.window()
        model = window.project_state.mark
        scan = model.open_sid
        previous_view = model.view()
        previous = tuple(model.plane(identity) for identity in ids)
        cloud, settings = page.state.full_points, page.state.settings
        window.status(f"Combining {len(ids)} planes …", workspace="mark")
        merge = yield lambda: merged_region(scan, previous)
        region = merge.plane
        detection = page.detection_for_work(len(region.indices))
        window.status(f"fitting {region.name} ({len(region.indices):,} pts, {detection.compute_backend}) ...",
                      workspace="mark")
        started = perf_counter()
        saved = window.project_state.view.catalogue.markers
        result = yield lambda: fit_merged_plane(
            merge, cloud, detection, settings.features, settings.markers.rim_max_move_mm,
            saved_observations=() if saved is None else saved,
        )
        yield from page.face.residual_map.cache.prepare(result.plane.to_dict(), result.plane.fit["plane"])
        with model.transaction():
            model.replace_planes(ids, (result.plane,))
            model.select(region.id)
        self._record_plane_edit(previous, (result.plane,), previous_view, label="Merge planes",
                                restored="Restored the original planes and stickers.")
        details = (*[f"Carried {source}" for source in result.carried], *result.refused)
        heading = f"Merged and fitted {len(ids)} planes as {region.name}"
        elapsed = perf_counter() - started
        page.feedback.append_fit_log(f"{heading} ({elapsed:.3f}s) · " + " · ".join(details))
        window.status(f"{heading} · {len(result.carried)} carried · Undo", workspace="mark",
                      details="\n".join(details))

    def _record_plane_edit(self, previous, replacements, view, *, label, restored):
        window = self.page.window()
        model = window.project_state.mark
        scan = model.open_sid
        recording = self.page.sticker_recording
        sticker_edit = recording.undo.track(scan, previous)
        original_ids = {plane.id for plane in previous}
        expected = dict.fromkeys(original_ids)
        expected.update({plane.id: plane.digest for plane in replacements})
        replacement_ids = tuple(plane.id for plane in replacements)

        def problem():
            if window.project_state.mark is not model:
                return "the Mark editing session was closed"
            current = {plane.id: plane.digest for plane in model.planes(scan)}
            if any(current.get(identity) != digest for identity, digest in expected.items()):
                return "a plane affected by this edit has changed"
            return None

        def restore_planes():
            with model.transaction():
                model.replace_planes(replacement_ids, previous, sid=scan)
                model.set_hidden(original_ids - view.hidden, False, sid=scan)
                model.set_hidden(original_ids & view.hidden, True, sid=scan)
                available = {plane.id for plane in model.planes(scan)}
                model.select_planes(view.selected_planes & available, view.active_plane_id, sid=scan)

        def announce_restored_planes(_result, workspace):
            if not replacements and workspace != "mark":
                self.page.stickers.save_all_scans()
            window.status(restored, workspace=workspace)

        window.edit_history.record_mark(UndoRecord(
            label, window.project_state.view.root,
            lambda _root: recording.restore_edit(sticker_edit, restore_planes),
            announce_restored_planes,
            unavailable_reason=problem,
        ))

    def delete_active_selection(self):
        """Delete the active item according to the selection and workspace."""
        project = self.page.window().project_state
        model = project.mark
        view = model.view()
        if view.focus == "circle":
            keys = project.selection.of_type(CircleKey)
            self.confirm_delete_circles(model.open_sid, [(key.plane, key.index) for key in keys if key.scan == model.open_sid])
            return
        ids = self.selected_plane_ids()
        if not ids and self.page.edits.active_plane_id is not None:
            ids = [self.page.edits.active_plane_id]
        self.delete_planes(ids)

    def confirm_delete_circles(self, scan, targets):
        """Confirm the named markers and reject a change to them while asking."""
        window = self.page.window()
        model = window.project_state.mark
        if model.open_sid != scan or window.job_queue.sequence.busy:
            return
        circles = [(plane, index, model.plane(plane, scan).entity("circle", index)) for plane, index in targets]
        circles = [entry for entry in circles if entry[2] is not None]
        if not circles:
            return
        names = [circle_label(circle) for _, _, circle in circles]
        prompt = f"Delete {names[0]}?" if len(names) == 1 else f"Delete {len(names)} markers?\n" + ", ".join(names)
        dialog = QMessageBox(QMessageBox.Question, "Delete marker", prompt,
                             QMessageBox.Yes | QMessageBox.Cancel, self.page)
        dialog.button(QMessageBox.Yes).setText("Delete")
        dialog.setDefaultButton(QMessageBox.Cancel)
        reply = window.dialogs.run(dialog)
        dialog.deleteLater()
        if reply != QMessageBox.Yes or self.page.closed:
            return
        if window.project_state.mark is not model or model.open_sid != scan or not all(
            self.page.edits.get_plane(plane) is not None and model.plane(plane, scan).entity("circle", index) is circle
            for plane, index, circle in circles
        ):
            raise UserError("The selected markers changed. Select them again.")
        self.delete_circles([(plane, index) for plane, index, _ in circles])

    def delete_circles(self, targets: list[tuple[int, int]]):
        """Remove the selected circles and refresh the edit selection."""
        by_plane: dict[int, set[int]] = {}
        for plane_id, circle_index in targets:
            by_plane.setdefault(plane_id, set()).add(int(circle_index))
        labels = []
        with self.page.window().project_state.mark.transaction():
            for plane_id, circle_indices in by_plane.items():
                plane = self.page.edits.get_plane(plane_id)
                if plane is None or not plane.get("fit"):
                    continue
                gone = self.page.edits.remove_entities(plane_id, "circle", sorted(circle_indices))
                labels.extend(
                    f"{plane['name']}/cir{int(c.get('circle_index', 0))}" for c in gone
                )
                if gone:
                    self.page.window().project_state.mark.set_active(plane_id)
        if labels:
            self.page.window().status("deleted " + ", ".join(labels), workspace="mark")

    def delete_planes(self, gids: list[int]):
        """Remove planes by identifier."""
        gids = sorted({gid for gid in gids if self.page.edits.get_plane(gid) is not None})
        if not gids:
            raise UserError("no active plane")
        window = self.page.window()
        model = window.project_state.mark
        previous = tuple(model.plane(identity) for identity in gids)
        view = model.view()
        model.delete_planes(gids)
        self._record_plane_edit(previous, (), view, label="Delete planes", restored="Restored the deleted planes and stickers.")
        window.status("deleted " + ", ".join(plane.name for plane in previous), workspace="mark")

    def rename_circle(self, text: str, plane_id, circle_index: int):
        """Circle names are marker labels: the same sticker gets the same name in every scan."""
        plane = self.page.edits.get_plane(plane_id)
        circle = None if plane is None else self.page.window().project_state.mark.plane(plane_id).entity("circle", circle_index)
        if circle is None:
            return
        default = f"cir{circle_index}"
        new_name = text.strip().replace("/", "-") or default
        clash = [
            (other_plane["name"], circle_label(other))
            for other_plane in self.page.edits.planes
            for other in ((other_plane.get("fit") or {}).get("circles") or [])
            if other is not circle and new_name != default and circle_label(other) == new_name
        ]
        if clash:
            self.page.window().status(f"name {new_name!r} already used on {clash[0][0]}", workspace="mark")
            self.refresh_tree()
            return
        if new_name == circle_label(circle):
            return
        window = self.page.window()
        model = window.project_state.mark
        scan = model.open_sid
        before = circle.get("name"), circle.get("name_auto")
        after = None if new_name == default else new_name, None
        self.page.edits.edit_entity(plane_id, "circle", circle_index, name=after[0], name_auto=after[1])
        key = scan, plane_id, circle_index
        undo = partial(self._undo_circle_name, key, entity_signature(circle), before, after)
        window.edit_history.record_mark(UndoRecord(
            "Sticker name", window.project_state.view.root, undo,
            lambda _result, workspace: window.status("Sticker name restored · Save in Mark to export it.",
                                                     workspace=workspace),
        ))
        window.status(f"Sticker renamed to {new_name} · Undo", workspace="mark")

    def _undo_circle_name(self, key, signature, before, after, _root):
        scan, plane_id, circle_index = key
        window = self.page.window()
        try:
            circle = window.project_state.mark.plane(plane_id, scan).entity("circle", circle_index)
        except KeyError:
            circle = None
        if (circle is None or entity_signature(circle) != signature
                or (circle.get("name"), circle.get("name_auto")) != after):
            raise UserError("This sticker changed after it was renamed.")
        self.page.edits.edit_entity(plane_id, "circle", circle_index, sid=scan, name=before[0], name_auto=before[1])

    def edit_plane_row(self, plane_id: int, visible: bool, new_name: str) -> None:
        plane = self.page.edits.get_plane(plane_id)
        if plane is None:
            return
        window = self.page.window()
        model = window.project_state.mark
        previous_name = plane["name"]
        renamed = bool(new_name and new_name != previous_name)
        with model.transaction():
            if visible != plane["visible"]:
                model.set_hidden([plane_id], not visible)
            if renamed:
                model.update_plane(plane_id, name=new_name)
        if renamed:
            key = model.open_sid, plane_id
            undo = partial(self._undo_plane_name, key, model.plane(plane_id).digest, previous_name)
            window.edit_history.record_mark(UndoRecord("Plane name", window.project_state.view.root, undo))

    def _undo_plane_name(self, key, digest, previous_name, _root):
        model = self.page.window().project_state.mark
        scan, plane_id = key
        try:
            current = model.plane(plane_id, scan)
        except KeyError as error:
            raise UserError("This plane was removed after it was renamed.") from error
        if current.digest != digest:
            raise UserError("This plane changed after it was renamed.")
        model.update_plane(plane_id, sid=scan, name=previous_name)
