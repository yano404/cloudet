"""Edit the project faces and refresh their result through the common survey."""

from dataclasses import dataclass
from functools import partial

from PySide6.QtCore import Qt

from cloudet.data.object_face_records import source_to_record
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.mark_assignment import mark_assignment_commands
from cloudet.gui.common.object_dialogs import ask_text, choose_face_destination, confirm_delete_face
from cloudet.gui.measure.catalogue_selection import CatalogueRow, CatalogueSelection
from cloudet.gui.measure.scene import SceneItemKind
from cloudet.gui.measure.stages import MeasureStage
from cloudet.register.mark_guides import MarkGuideChange
from cloudet.measure.inspection_edits import apply_inspection_edit, move_measured_face_points
from cloudet.measure.survey_workflow import refit_after_edit
from cloudet.register.object_edits import edit_objects
from cloudet.register.object_source_edits import move_scan_sources
from cloudet.register.object_undo import reversible_object_edit


@dataclass(frozen=True)
class _Move:
    origin: CatalogueSelection
    version: object


class ObjectOperations:
    """Collect user choices, then let the saved model and survey own their effects."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.pending = None
        self.only_face = None
        tree = page.browser.tree
        tree.setContextMenuPolicy(Qt.CustomContextMenu)
        tree.customContextMenuRequested.connect(self._face_menu)
        self.window.keys.add_view_keys("measure", self.window.view3d.plotter, {
            "v": lambda: self._guard(lambda: self.show_only(self.page.selected_face)),
        })
        for button, action in ((page.browser.new_object, self.new_object), (page.next_pick.new_face, self.new_face),
                               (page.browser.move, self.move), (page.add_mark_plane, self.add_mark_plane)):
            button.clicked.connect(lambda _checked=False, command=action: self.window.guard(command, workspace="measure"))

    def select(self, selection):
        """Enable the actions that apply to the current saved selection."""
        editable = not self.window.files.read_only
        self.page.browser.new_object.setEnabled(editable)
        self.page.next_pick.new_face.setEnabled(editable)
        self.page.add_mark_plane.setEnabled(editable and self.page.mark_guide is not None)
        self.page.browser.move.setEnabled(editable and selection is not None and selection.face is not None)

    def new_object(self):
        """Ask for an object name and save the empty object."""
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            name = name.strip()
            root = self.window.project_state.view.root
            edit = partial(edit_objects, root, "new object", name.replace(" ", "_"), name)
            self.page.run_edit("Saving the object …", self._save_steps(root, edit, "Object saved."))

    def new_face(self):
        """Save an empty face and route the next Pick to it."""
        version = self.page.catalogue.require_version()
        selection = self.page.catalogue_selection
        owner = selection.owner if selection is not None else None
        title = "Unassigned" if owner is None else owner.name
        name = ask_text(self.window, "New face", f"Face name in {title}:")
        if not name or not name.strip():
            return
        choice = (owner.id if owner is not None else None), name.strip()
        root = self.window.project_state.view.root
        edit = partial(edit_objects, root, "new face", *choice, expected_version=version)
        self.page.run_edit("Saving the face …", self._save_steps(root, edit, "Face saved.", route_to=choice))

    def _guard(self, command):
        self.window.guard(command, workspace="measure")

    def move(self):
        """Ask the operator to indicate the destination face in the scene."""
        self.pending = self._move_selection()
        self.only_face = None
        self.page.assembly.cancel()
        self.window.status("Click another face in 3D to move the points. Esc cancels.", workspace="measure")

    def _move_selection(self):
        selection = self.page.catalogue_selection
        if selection is None or selection.face is None:
            raise UserError("Select a face or one of its sources.")
        version = self.page.catalogue.require_version()
        if not any(face.id != selection.face_id for _, face in self.page.objects.faces()):
            raise UserError("Make a destination face first.")
        return _Move(selection, version)

    def move_to_face(self):
        """Choose a face from the list for the Browser's move command."""
        move = self._move_selection()
        faces = [(owner, face) for owner, face in self.page.objects.faces() if face.id != move.origin.face_id]
        destination = choose_face_destination(self.window, faces)
        if destination is not None:
            self._move_to(destination, move)

    def cancel_move(self):
        """Cancel choosing a destination without saving."""
        if self.pending is not None:
            self.pending = None
            self.window.status("Move cancelled.", workspace="measure")
            return True
        return False

    def finish_move(self, target):
        """Save a move to the face deliberately indicated in the view."""
        if self.pending is None:
            return False
        if target == self.pending.origin.face_id:
            return True
        pending, self.pending = self.pending, None
        self._move_to(target, pending)
        return True

    def _move_to(self, target, move):
        selection, version = move.origin, move.version
        origin = selection.face_id
        root = self.window.project_state.view.root
        face = self.page.objects.face(origin)
        if selection.kind is CatalogueRow.PHOTOGRAMMETRY:
            edit = partial(edit_objects, root, "move photo", face.photo, target, from_face=origin,
                           expected_version=version)
        elif (selection.kind is CatalogueRow.FACE and self.page.faces.record is not None
              and self.page.faces.record.is_current):
            edit = partial(move_measured_face_points, root, origin, target, self.page.faces.record, expected_version=version)
        else:
            index = selection.source.index_in(face.sources) if selection.source is not None else None
            if selection.source is not None and index is None:
                raise UserError("The source assignment changed. Select it again.")
            edit = partial(move_scan_sources, root, origin, target, source_index=index,
                           expected=tuple(map(source_to_record, face.sources)), expected_version=version)
        name = self.page.face_name(target)
        self.page.run_edit("Moving the points …", self._save_steps(
            root, edit, f"Points moved to {name}.", selected=target, refit=True))

    def show_only(self, identity):
        """Toggle the visibility of all other object face marks."""
        if identity is not None:
            self.only_face = None if self.only_face == identity else identity
            self.page.refresh_face_guides()
            self.window.status("Showing all faces." if self.only_face is None else f"Showing only {self.page.face_name(identity)}.",
                               workspace="measure")

    def _face_menu(self, point):
        tree = self.page.browser.tree
        row = tree.itemAt(point)
        if row is None:
            return
        key = row.data(0, Qt.UserRole)
        if not key or key[0] != "face":
            return
        identity = key[1]
        tree.setCurrentItem(row)
        editable = not self.window.files.read_only
        commands = (
            ("Rename face…", (lambda: self._guard(partial(self._rename_face, identity))) if editable else None),
            ("Delete face", (lambda: self._guard(partial(self._delete_face, identity))) if editable else None),
            ("Move points to…", (lambda: self._guard(self.move_to_face)) if editable else None),
            ("Show all faces" if self.only_face == identity else "Show only this face",
             partial(self.show_only, identity), "Shortcut: V"),
        )
        action_menu(tree, tree.viewport().mapToGlobal(point), commands)

    def _rename_face(self, identity):
        name = ask_text(self.window, "Rename face", self.page.face_name(identity), self.page.objects.face(identity).name)
        if name and name.strip():
            self._save_face_edit("rename face", identity, name)

    def _delete_face(self, identity):
        if confirm_delete_face(self.window, self.page.face_name(identity)):
            if self.only_face == identity:
                self.only_face = None
            self._save_face_edit("delete face", identity)

    def _save_face_edit(self, command, identity, value=None):
        root = self.window.project_state.view.root
        version = self.page.catalogue.require_version()
        edit = partial(edit_objects, root, command, identity, value, expected_version=version)
        self.page.run_edit("Saving the face …", self._save_steps(root, edit, "Face catalogue saved.", refit=True))

    def add_mark_plane(self):
        """Assign the indicated Mark plane to the selected object face."""
        guide, face = self.page.mark_guide, self.page.selected_face
        if guide is None or face is None:
            raise UserError("Select an object face, then click a Mark plane outline in 3D.")
        self._save_mark_plane(MarkGuideChange(guide, face, assign=True))

    def scene_menu(self, target, position):
        """Offer the placed Mark plane's shared commands beside its outline."""
        if target.kind is SceneItemKind.PHOTO:
            names = self.page.viewport.photos
            names = tuple(sorted(names)) if target.identity in names else (target.identity,)
            action = None if self.window.files.read_only else lambda: self._guard(partial(self._move_photos, names))
            action_menu(self.window.view3d.plotter, position, (("Move points to…", action),))
            return
        if self.page.stage is not MeasureStage.FACES or target.kind is not SceneItemKind.MARK_PLANE:
            return
        key = target.identity, target.plane_id
        guide = next((guide for guide in self.page.face_search.guides.marks if guide.key == key), None)
        if guide is None:
            return
        selected = self.page.selected_face
        objects = self.page.objects
        linked = self._face_using_mark(key, selected)
        commands = mark_assignment_commands(self.window, guide, selected, linked, objects, self._save_mark_plane)
        action_menu(self.window.view3d.plotter, position, commands)

    def _move_photos(self, names):
        version = self.page.catalogue.require_version()
        requested = set(names)
        faces = [(owner, face) for owner, face in self.page.objects.faces() if not requested <= set(face.photo)]
        destination = choose_face_destination(self.window, faces)
        if destination is not None:
            root = self.window.project_state.view.root
            edit = partial(edit_objects, root, "move photo", names, destination, expected_version=version)
            self.page.run_edit("Moving the points …", self._save_steps(
                root, edit, "Photogrammetry points moved.", selected=destination, refit=True))

    def _face_using_mark(self, key, selected):
        faces = self.page.objects.faces()
        assigned = [face.id for _, face in faces
                    if any(source.mark_key == key for source in face.sources)
                    and key not in face.decisions.excluded_marks]
        if assigned:
            return assigned[0]
        face = self.page.objects.face(selected) if selected is not None else None
        found = self.page.face_search.result(selected) if face is not None else None
        if found is not None and key not in face.decisions.excluded_marks:
            if any(source.mark_key == key for source in found.sources):
                return selected
        return None

    def _save_mark_plane(self, change):
        version = self.page.catalogue.require_version()
        root = self.window.project_state.view.root
        title = self.page.face_name(change.face)
        active = "Adding the Mark plane …" if change.assign else "Removing the Mark plane …"
        finished = f"Added the Mark plane to {title}." if change.assign else f"Removed the Mark plane from {title}."
        notices = []
        edit = partial(change.save, root, version, notices=notices)
        self.page.run_edit(active, self._save_steps(root, edit, finished, selected=change.face, refit=True,
                                                    notices=notices))

    def set_photo_use(self, face_id, point, use, *, expected_record):
        """Refit after retaining or excluding one of this face's photo points."""
        version = self.page.catalogue.require_version()
        root = self.window.project_state.view.root
        edit = partial(edit_objects, root, "use photo point in face", face_id, (point, use), expected_version=version)
        edit = partial(apply_inspection_edit, root, expected_record, edit)
        result = f"{point} included in the face fit." if use else f"{point} excluded from the face fit."
        self.page.run_edit("Saving photo point use and recalculating …", self._save_steps(root, edit, result, refit=True))

    def _save_steps(self, root, edit, message, *, selected=None, route_to=None, refit=False, notices=()):
        try:
            objects, undo = yield partial(reversible_object_edit, root, edit)
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"Edit could not be saved: {error}", workspace="measure")
            return
        if undo is None and notices:
            self.window.status(" ".join(dict.fromkeys(notices)), workspace="measure")
            return
        self.window.catalogue_edits.remember("Face catalogue edit", root, undo, refit=refit)
        self.page.apply_objects(objects, refitting=refit)
        if route_to is not None:
            owner, name = route_to
            faces = objects.unassigned if owner is None else objects.object(owner).faces
            selected = next(face.id for face in faces if face.name == name)
        if selected is not None:
            self.page.browser.choose_face(selected)
        if refit:
            try:
                record = yield partial(refit_after_edit, root)
                self.page.faces.show_record(record)
            except (OSError, ValueError) as error:
                message += f" Measure could not finish: {error}"
        else:
            self.page.faces.reload()
        self.window.status(" ".join((message, *dict.fromkeys(notices))), workspace="measure")
