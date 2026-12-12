"""Edit the project faces and refresh their result through the common survey."""

from functools import partial

from cloudet.data.object_face_records import source_to_record
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_destination, ask_text, face_options
from cloudet.measure.face_guides import assign_mark_guide
from cloudet.measure.survey_workflow import refit_after_edit
from cloudet.register.object_edits import edit_objects
from cloudet.register.object_source_edits import move_scan_sources


class ObjectOperations:
    """Collect user choices, then let the saved model and survey own their effects."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.selection = None
        for button, action in ((page.browser.new_object, self.new_object), (page.next_pick.new_face, self.new_face),
                               (page.browser.move, self.move), (page.add_mark_plane, self.add_mark_plane)):
            button.clicked.connect(lambda _checked=False, command=action: self.window.guard(command, workspace="measure"))

    def select(self, selection):
        """Enable the actions that apply to the current saved selection."""
        self.selection = selection
        editable = not self.window.files.read_only
        self.page.browser.new_object.setEnabled(editable)
        self.page.next_pick.new_face.setEnabled(editable)
        self.page.add_mark_plane.setEnabled(editable and self.page.mark_guide is not None)
        self.page.browser.move.setEnabled(editable and bool(selection) and selection[0] in
                                          ("face", "source", "photogrammetry"))

    def new_object(self):
        """Ask for an object name and save the empty object."""
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            name = name.strip()
            root = self.window.project_state.view.root
            edit = partial(edit_objects, root, "new object", name.replace(" ", "_"), name)
            self.page.run_edit("Saving the object …", self._edit_steps(root, edit, "Object saved."))

    def new_face(self):
        """Save an empty face and route the next Pick to it."""
        version = self.page.require_object_listing()
        owner = None
        if self.selection is not None:
            kind, *key = self.selection
            if kind == "object":
                owner = key[0]
            elif kind in ("face", "source", "photogrammetry"):
                parent = self.page.objects.owner(key[0])
                owner = None if parent is None else parent.id
        title = "Unassigned" if owner is None else self.page.objects.object(owner).name
        name = ask_text(self.window, "New face", f"Face name in {title}:")
        if not name or not name.strip():
            return
        choice = owner, name.strip()
        root = self.window.project_state.view.root
        edit = partial(edit_objects, root, "new face", *choice, expected_version=version)
        self.page.run_edit("Saving the face …", self._edit_steps(root, edit, "Face saved.", route_to=choice))

    def move(self):
        """Move the selected source or face's scan sources to a chosen face."""
        if not self.selection or self.selection[0] in ("object", "unassigned"):
            raise UserError("Select a face or one of its sources.")
        version = self.page.require_object_listing()
        root = self.window.project_state.view.root
        kind, origin, *selection = self.selection
        face = self.page.objects.face(origin)
        candidates = [option for option in face_options(self.page.objects.faces())
                      if option.identity != origin]
        if not candidates:
            raise UserError("Make a destination face first.")
        destination = ask_destination(self.window, "Move to face", "Move the selected points to:", candidates)
        if destination is None:
            return
        target = destination.identity
        if kind == "photogrammetry":
            edit = partial(edit_objects, root, "move photo", face.photo, target, from_face=origin,
                           expected_version=version)
        else:
            index = selection[0] if kind == "source" else None
            edit = partial(move_scan_sources, root, origin, target, source_index=index,
                           expected=tuple(map(source_to_record, face.sources)), expected_version=version)
        self.page.run_edit("Moving the sources …", self._edit_steps(
            root, edit, f"Sources moved to {destination.label}.", selected=target, refit=True))

    def add_mark_plane(self):
        """Assign the indicated Mark plane to the selected object face."""
        guide, face = self.page.mark_guide, self.page.selected_face
        if guide is None or face is None:
            raise UserError("Select an object face, then click a Mark plane outline in 3D.")
        version = self.page.require_object_listing()
        root = self.window.project_state.view.root
        edit = partial(assign_mark_guide, root, face, guide, version)
        self.page.run_edit("Adding the Mark plane …", self._edit_steps(
            root, edit, f"Added the Mark plane to {self.page.face_name(face)}.", selected=face, refit=True))

    def set_photo_use(self, face_id, point, use):
        """Refit after retaining or excluding one of this face's photo points."""
        version = self.page.require_object_listing()
        root = self.window.project_state.view.root
        edit = partial(edit_objects, root, "use photo point in face", face_id, (point, use), expected_version=version)
        result = f"{point} included in the face fit." if use else f"{point} excluded from the face fit."
        self.page.run_edit("Saving photo point use and recalculating …", self._edit_steps(root, edit, result, refit=True))

    def _edit_steps(self, root, edit, message, *, selected=None, route_to=None, refit=False):
        try:
            objects = yield edit
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"Edit could not be saved: {error}", workspace="measure")
            return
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
        self.window.status(message, workspace="measure")
