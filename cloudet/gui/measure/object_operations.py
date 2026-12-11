"""Edit the project faces and refresh their result through the common survey."""

from functools import partial

from PySide6.QtWidgets import QDialog

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_item, ask_new_face, ask_text
from cloudet.gui.register.mark_face_assignment import MarkFacesDialog
from cloudet.measure.survey_workflow import refit_active_survey
from cloudet.register.mark_assignments import apply_mark_choices, read_mark_choices
from cloudet.register.object_edits import edit_objects
from cloudet.register.object_source_edits import move_scan_sources


class ObjectOperations:
    """Collect user choices, then let the saved model and survey own their effects."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.selection = None
        for button, action in ((page.browser.new_object, self.new_object), (page.next_pick.new_face, self.new_face),
                               (page.browser.move, self.move), (page.next_pick.mark_faces, self.mark_faces)):
            button.clicked.connect(lambda _checked=False, command=action: self.window.guard(command, workspace="measure"))

    def select(self, selection):
        """Enable the actions that apply to the current saved selection."""
        self.selection = selection
        editable = not self.window.files.read_only
        self.page.browser.new_object.setEnabled(editable)
        self.page.next_pick.new_face.setEnabled(editable)
        self.page.next_pick.mark_faces.setEnabled(editable)
        self.page.browser.move.setEnabled(editable and bool(selection) and selection[0] in
                                          ("face", "source", "photogrammetry"))

    def _run(self, label, steps):
        self.window.files.require_editable()
        self.window.status_now(label, workspace="measure")
        self.window.job_queue.sequence.start(
            label, steps, snapshot=lambda: self.window.project_state.view.input_revision,
            apply=lambda deliver: self.window.guard(deliver, workspace="measure", completing=True),
        )

    def new_object(self):
        """Ask for an object name and save the empty object."""
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            name = name.strip()
            root = self.window.project_state.view.root
            edit = partial(edit_objects, root, "new object", name.replace(" ", "_"), name)
            self._run("Saving the object …", self._edit_steps(root, edit, "Object saved."))

    def new_face(self):
        """Save an empty face and route the next Pick to it."""
        choice = ask_new_face(self.window, self.page.objects)
        if choice is None:
            return
        owner, name = choice
        root = self.window.project_state.view.root
        edit = partial(edit_objects, root, "new face", owner, name)
        self._run("Saving the face …", self._edit_steps(root, edit, "Face saved.", route_to=choice))

    def move(self):
        """Move the selected source or face's scan sources to a chosen face."""
        if not self.selection or self.selection[0] in ("object", "unassigned"):
            raise UserError("Select a face or one of its sources.")
        kind, origin, *selection = self.selection
        candidates = {label: identity for identity, label in self.page.face_choices() if identity != origin}
        if not candidates:
            raise UserError("Make a destination face first.")
        destination = ask_item(self.window, "Move to face", "Move the selected points to:", candidates)
        if destination is None:
            return
        root = self.window.project_state.view.root
        face = self.page.objects.face(origin)
        target = candidates[destination]
        if kind == "photogrammetry":
            edit = partial(edit_objects, root, "move photo", face.photo, target)
        else:
            index = selection[0] if kind == "source" else None
            edit = partial(move_scan_sources, root, origin, target, source_index=index, expected=tuple(face.sources))
        self._run("Moving the sources …", self._edit_steps(root, edit, f"Sources moved to {destination}.",
                                                            selected=target, refit=True))

    def mark_faces(self):
        """Open the same Mark face choices as Register and measure the accepted assignment."""
        view = self.window.project_state.view
        self._run("Reading the Mark planes …", self._mark_steps(view.root, view.settings.rules))

    def set_photo_use(self, face_id, point, use):
        """Refit after retaining or excluding one of this face's photo points."""
        root = self.window.project_state.view.root
        edit = partial(edit_objects, root, "use photo point in face", face_id, (point, use))
        result = f"{point} included in the face fit." if use else f"{point} excluded from the face fit."
        self._run("Saving photo point use and recalculating …", self._edit_steps(root, edit, result, refit=True))

    def _mark_steps(self, root, rules):
        selection = yield partial(read_mark_choices, root, rules)
        dialog = MarkFacesDialog(self.window, selection.marks, selection.objects.faces(), selection.previous)
        if self.window.run_dialog(dialog) != QDialog.Accepted:
            self.window.status("Mark face choices kept.", workspace="measure")
            return
        choices = dialog.assignments()
        changed = sum(choice != selection.previous.get(key) for key, choice in choices.items())
        if not changed:
            self.window.status("Mark face choices unchanged.", workspace="measure")
            return
        edit = partial(apply_mark_choices, root, rules, selection, choices)
        yield from self._edit_steps(root, edit, f"Changed {changed} Mark face assignments.", refit=True)

    def _edit_steps(self, root, edit, message, *, selected=None, route_to=None, refit=False):
        try:
            objects = yield edit
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"Edit could not be saved: {error}", workspace="measure")
            return
        if refit:
            self.page.faces.show_record(None)
        self.page.apply_objects(objects)
        if route_to is not None:
            owner, name = route_to
            faces = objects.unassigned if owner is None else objects.object(owner).faces
            selected = next(face.id for face in faces if face.name == name)
            self.page.next_pick.choose_destination(selected)
        if selected is not None:
            self.page.browser.choose_face(selected)
        if refit:
            try:
                record = yield partial(refit_active_survey, root)
                self.page.faces.show_record(record)
            except (OSError, ValueError) as error:
                message += f" Measure could not finish: {error}"
        else:
            self.page.faces.reload()
        self.window.status(message, workspace="measure")
