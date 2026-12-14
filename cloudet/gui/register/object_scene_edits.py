"""Save changes requested by pointing at the Objects scene."""

from functools import partial

import numpy as np

from cloudet.data.files import project_writer
from cloudet.data.object_storage import objects_path
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.gui.common.edit_history import UndoRecord
from cloudet.gui.common.mark_assignment import face_title, mark_assignment_commands
from cloudet.gui.common.object_dialogs import ask_text, choose_face_destination, choose_object_destination, confirm_delete_face
from cloudet.core.text import counted
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.register.object_tree import require_browser_inputs
from cloudet.data.object_undo import reversible_object_edit
from cloudet.register.photo_inclusion import exclude_points_and_pairs


class ObjectSceneEdits:
    """Check the displayed inputs before saving a scene edit."""

    def __init__(self, tab, clear_photos):
        self.tab = tab
        self.window = tab.window
        self.clear_photos = clear_photos

    def exclude_photo(self, browser, names):
        self.window.files.require_editable()
        root = browser.root
        if root != self.window.project_state.view.root:
            return
        if self.tab.reads.wanted is not None:
            self.show_updating()
            return
        selected = [name for name in names if browser.photo.get(name).use]
        try:
            with project_writer(root):
                require_browser_inputs(browser)
                version = dict(browser.versions)[photogrammetry_path(root)]
                restore = exclude_points_and_pairs(root, selected, expected_version=version)
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"Points could not be left out. {error}", workspace="register")
            return
        if restore is not None:
            self.window.edit_history.record(UndoRecord(
                "Photogrammetry exclusion", root, restore,
                lambda _result, _workspace: self.tab.after_stickers_saved(
                    "Photogrammetry exclusion undone.", include_precheck=True, records=("photo", "matches")),
                operation_id=restore.operation_id,
            ))
        self.tab.after_stickers_saved(f"{counted(len(selected), 'point')} left out · Undo", include_precheck=True,
                                     records=("photo", "matches"))

    def show_updating(self):
        self.window.status("Updating… try again in a moment.", workspace="register")

    def delete_face(self, browser, identity):
        """Confirm and delete a face through the catalogue's shared edit."""
        if confirm_delete_face(self.window, face_title(browser.objects, identity)):
            self.save_catalogue(browser, "Face deletion", "delete face", identity, None)

    def move_photos(self, browser, names):
        """Choose the receiving face without picking through photo points in 3D."""
        requested = set(names)
        candidates = [(owner, face) for owner, face in browser.objects.faces() if not requested <= set(face.photo)]
        destination = choose_face_destination(self.window, candidates)
        if destination is not None:
            self.save_catalogue(browser, "Photogrammetry move", "move photo", names, destination)

    def face_destinations(self, browser, identity):
        """List the other scopes, including empty objects and Unassigned."""
        objects = browser.objects
        owner = objects.owner(identity)
        name = objects.face(identity).name
        scopes = [scope for scope in objects.scopes(include_empty=True) if scope.owner is not owner]
        blocked = {scope.identity: f"{scope.name} already has a face named {name}."
                   for scope in scopes if objects.face_name_taken(name, scope.owner)}
        return scopes, blocked

    def move_face(self, browser, identity, scopes, blocked):
        """Collect the new owner and save against the catalogue the menu displayed."""
        destination = choose_object_destination(self.window, scopes, blocked)
        if destination is not None:
            self.save_catalogue(browser, "Face move", "move face", identity, destination.identity)

    def new_face(self, browser, names, owner):
        sources = {browser.objects.face_of_photo(name).id for name in names
                   if browser.objects.face_of_photo(name) is not None}
        counts = [f"{face_title(browser.objects, face)}: {len(set(browser.objects.face(face).photo) - set(names))} points remain"
                  for face in sorted(sources)]
        details = "\n".join([f"Move {len(names)} selected photogrammetry points.", *counts, "Face name"])
        name = ask_text(self.window, f"New face under {owner}", details, write_button="Create")
        if name and name.strip():
            self.save_catalogue(browser, "New face", "new face from photo", names, name)

    def new_empty_face(self, browser, owner):
        """Name an empty face directly in the object chosen in the Browser."""
        self.window.files.require_editable()
        name = browser.objects.object(owner).name
        face = ask_text(self.window, f"New face under {name}", "Face name", write_button="Create")
        if face and face.strip():
            self.save_catalogue(browser, "New face", "new face", owner, face)

    def save_catalogue(self, browser, label, operation, target, value):
        root = browser.root
        if root != self.window.project_state.view.root:
            return
        version = dict(browser.versions)[objects_path(root)]
        notices = []
        command = partial(edit_objects, root, operation, target, value, expected_version=version, notices=notices,
                          snapshot=browser.objects, authored=True)
        if self.save(browser, label, command, notices=notices):
            self.clear_photos()

    def mark_commands(self, browser, face, guide):
        linked = browser.mark_links.get(guide.key)
        if linked is None and face is not None:
            photos = browser.objects.face(face).photo
            points = [browser.placed_photo[name] for name in photos if name in browser.placed_photo]
            if points:
                distance = float(np.median(guide.plane.distances(points)))
                title = face_title(browser.objects, face)
                self.window.status(f"{guide.scan} · {distance:.3g} mm from {title} photogrammetry.", workspace="register")
        return mark_assignment_commands(self.window, guide, face, linked, browser.objects, partial(self._edit_mark, browser))

    def _edit_mark(self, browser, change):
        root = browser.root
        version = dict(browser.versions)[objects_path(root)]
        notices = []
        self.save(browser, change.label, partial(change.save, root, version, notices=notices, authored=True), notices=notices)

    def save(self, browser, label, command, *, notices=()):
        """Save an edit and add its inverse to the window's Edit menu."""
        self.window.files.require_editable()
        root = browser.root
        if root != self.window.project_state.view.root:
            return False
        if self.tab.reads.wanted is not None:
            self.show_updating()
            return False

        def save_current():
            require_browser_inputs(browser)
            return command()

        try:
            objects, undo = reversible_object_edit(root, save_current, before_objects=browser.objects, authored=True)
        except (OSError, KeyError, ValueError) as error:
            self.window.status(f"{label} could not be saved. {error}", workspace="register")
            return False
        self.window.catalogue_edits.remember(label, root, undo)
        messages = ([f"{label} saved."] if undo is not None or not notices else []) + list(dict.fromkeys(notices))
        self.tab.publish_object_edit(objects, completed=" ".join(messages))
        return True
